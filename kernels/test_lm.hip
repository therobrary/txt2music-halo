#include "halo_lm.h"

#include <hip/hip_runtime.h>
#include <zlib.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
uint16_t u16(const uint8_t* p) { return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8); }
uint32_t u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
bool read_file(const char* path, std::vector<uint8_t>& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.seekg(0, std::ios::end);
    const auto sz = in.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    return out.empty() || static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), sz));
}
bool zip_member(const std::vector<uint8_t>& zip, const std::string& wanted, std::vector<uint8_t>& out) {
    if (zip.size() < 22) return false;
    size_t eocd = zip.size() - 22;
    const size_t min_p = zip.size() > 65557 ? zip.size() - 65557 : 0;
    while (eocd > min_p && u32(zip.data() + eocd) != 0x06054b50U) --eocd;
    if (u32(zip.data() + eocd) != 0x06054b50U) return false;
    const uint16_t entries = u16(zip.data() + eocd + 10);
    size_t pos = u32(zip.data() + eocd + 16);
    for (uint16_t n = 0; n < entries; ++n) {
        if (pos + 46 > zip.size() || u32(zip.data() + pos) != 0x02014b50U) return false;
        const uint16_t method = u16(zip.data() + pos + 10);
        const uint32_t comp = u32(zip.data() + pos + 20);
        const uint32_t uncomp = u32(zip.data() + pos + 24);
        const uint16_t nlen = u16(zip.data() + pos + 28);
        const uint16_t elen = u16(zip.data() + pos + 30);
        const uint16_t clen = u16(zip.data() + pos + 32);
        const uint32_t loff = u32(zip.data() + pos + 42);
        const std::string name(reinterpret_cast<const char*>(zip.data() + pos + 46), nlen);
        if (name == wanted || name == wanted + ".npy") {
            const size_t dpos = loff + 30U + u16(zip.data() + loff + 26) + u16(zip.data() + loff + 28);
            out.resize(uncomp);
            if (method == 0) { std::memcpy(out.data(), zip.data() + dpos, uncomp); return true; }
            if (method != 8) return false;
            z_stream zs{};
            zs.next_in = const_cast<Bytef*>(zip.data() + dpos);
            zs.avail_in = comp;
            zs.next_out = out.data();
            zs.avail_out = uncomp;
            if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) return false;
            const int r = inflate(&zs, Z_FINISH);
            inflateEnd(&zs);
            return r == Z_STREAM_END && zs.total_out == uncomp;
        }
        pos += 46U + nlen + elen + clen;
    }
    return false;
}
template <typename T>
bool parse_npy_1d(const std::vector<uint8_t>& npy, std::vector<T>& out) {
    if (npy.size() < 10 || std::memcmp(npy.data(), "\x93NUMPY", 6) != 0) return false;
    const uint8_t major = npy[6];
    const size_t hlen = major == 1 ? u16(npy.data() + 8) : u32(npy.data() + 8);
    const size_t dpos = (major == 1 ? 10 : 12) + hlen;
    if (dpos > npy.size()) return false;
    const size_t bytes = npy.size() - dpos;
    if (bytes % sizeof(T) != 0) return false;
    out.resize(bytes / sizeof(T));
    std::memcpy(out.data(), npy.data() + dpos, bytes);
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s ace_lm_w8a16.safetensors lm_golden.npz\n", argv[0]);
        return 2;
    }
    std::vector<uint8_t> zip, npy_ids, npy_v, npy_i, npy_gen;
    if (!read_file(argv[2], zip) ||
        !zip_member(zip, "input_ids", npy_ids) ||
        !zip_member(zip, "d2_prefill_top64_v", npy_v) ||
        !zip_member(zip, "d2_prefill_top64_i", npy_i) ||
        !zip_member(zip, "d2_gen_tokens", npy_gen)) {
        std::fprintf(stderr, "failed reading %s\n", argv[2]);
        return 2;
    }
    std::vector<int64_t> ids64, ref_i64, ref_gen64;
    std::vector<float> ref_v;
    if (!parse_npy_1d(npy_ids, ids64) || !parse_npy_1d(npy_v, ref_v) ||
        !parse_npy_1d(npy_i, ref_i64) || !parse_npy_1d(npy_gen, ref_gen64)) {
        std::fprintf(stderr, "failed parsing npy arrays\n");
        return 2;
    }
    std::vector<int32_t> ids(ids64.begin(), ids64.end());

    // 1. Full-vocab parity + HIP-graphed decode benchmark
    HaloLmConfig cfg{};
    cfg.weights_path = argv[1];
    cfg.depth = 2;
    cfg.max_seq_len = 2048;
    cfg.music_vocab_start = -1;
    cfg.music_vocab_size = 0;

    HaloLmEngine* eng = halo_lm_create(&cfg);
    if (!eng) {
        std::fprintf(stderr, "halo_lm_create failed\n");
        return 1;
    }

    HaloLmResult res{};
    const auto tp0 = std::chrono::steady_clock::now();
    if (halo_lm_prefill(eng, ids.data(), static_cast<int>(ids.size()), &res) != 0) {
        std::fprintf(stderr, "prefill failed\n");
        return 1;
    }
    const auto tp1 = std::chrono::steady_clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    std::vector<float> h_logits(static_cast<size_t>(res.vocab_size));
    if (hipMemcpy(h_logits.data(), res.logits, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        std::fprintf(stderr, "hipMemcpy logits failed\n");
        return 1;
    }

    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t k = 0; k < ref_v.size(); ++k) {
        const double a = ref_v[k];
        const double b = h_logits[static_cast<size_t>(ref_i64[k])];
        dot += a * b; na += a * a; nb += b * b;
    }
    const double cos_sim = dot / std::sqrt(na * nb);
    const bool argmax_ok = (res.argmax_token == static_cast<int>(ref_gen64[0]));
    std::printf("Prefill (%zu tok): %.2f ms | top64_cos=%.6f | argmax=%d (ref=%lld, match=%s)\n",
                ids.size(), prefill_ms, cos_sim, res.argmax_token,
                static_cast<long long>(ref_gen64[0]), argmax_ok ? "YES" : "NO");

    // Capture HIP Graph & benchmark 64 full-vocab decode tokens
    halo_lm_capture_decode_graph(eng);
    int tok = res.argmax_token;
    int pos = static_cast<int>(ids.size());
    // 2 warmup steps
    for (int w = 0; w < 2; ++w) { halo_lm_decode_step(eng, tok, pos++, &res); tok = res.argmax_token; }
    const auto td0 = std::chrono::steady_clock::now();
    for (int s = 0; s < 64; ++s) {
        halo_lm_decode_step(eng, tok, pos++, &res);
        tok = res.argmax_token;
    }
    const auto td1 = std::chrono::steady_clock::now();
    const double dec_full_s = std::chrono::duration<double>(td1 - td0).count();
    std::printf("Full-vocab (280845) HIP-Graph decode: 64 tok in %.3f s (%.2f tok/s)\n",
                dec_full_s, 64.0 / dec_full_s);
    halo_lm_destroy(eng);

    // 2. Sliced music-vocab (32768) HIP-Graph decode benchmark
    cfg.music_vocab_start = 248077;  // top 32768 music token slice
    cfg.music_vocab_size = 32768;
    eng = halo_lm_create(&cfg);
    if (!eng) return 1;
    halo_lm_prefill(eng, ids.data(), static_cast<int>(ids.size()), &res);
    halo_lm_capture_decode_graph(eng);
    tok = res.argmax_token;
    pos = static_cast<int>(ids.size());
    for (int w = 0; w < 2; ++w) { halo_lm_decode_step(eng, tok, pos++, &res); tok = res.argmax_token; }
    const auto tm0 = std::chrono::steady_clock::now();
    for (int s = 0; s < 256; ++s) {
        halo_lm_decode_step(eng, tok, pos++, &res);
        tok = res.argmax_token;
    }
    const auto tm1 = std::chrono::steady_clock::now();
    const double dec_music_s = std::chrono::duration<double>(tm1 - tm0).count();
    std::printf("Music-slice (32768) HIP-Graph decode: 256 tok in %.3f s (%.2f tok/s)\n",
                dec_music_s, 256.0 / dec_music_s);
    halo_lm_destroy(eng);

    return (cos_sim >= 0.999 && argmax_ok) ? 0 : 1;
}
