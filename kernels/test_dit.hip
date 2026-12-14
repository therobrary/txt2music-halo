#include "halo_dit.h"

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
bool parse_npy(const std::vector<uint8_t>& npy, std::vector<T>& out, std::vector<size_t>& shape) {
    if (npy.size() < 10 || std::memcmp(npy.data(), "\x93NUMPY", 6) != 0) return false;
    const uint8_t major = npy[6];
    const size_t hlen = major == 1 ? u16(npy.data() + 8) : u32(npy.data() + 8);
    const size_t pfx = major == 1 ? 10 : 12;
    const std::string hdr(reinterpret_cast<const char*>(npy.data() + pfx), hlen);
    const size_t sp = hdr.find("'shape'");
    const size_t l = hdr.find('(', sp), r = hdr.find(')', l);
    size_t i = l + 1;
    while (i < r) {
        while (i < r && (hdr[i] == ' ' || hdr[i] == ',')) ++i;
        if (i == r) break;
        size_t d = 0;
        while (i < r && hdr[i] >= '0' && hdr[i] <= '9') d = d * 10 + static_cast<size_t>(hdr[i++] - '0');
        shape.push_back(d);
    }
    const size_t dpos = pfx + hlen;
    const size_t bytes = npy.size() - dpos;
    if (bytes % sizeof(T) != 0) return false;
    out.resize(bytes / sizeof(T));
    std::memcpy(out.data(), npy.data() + dpos, bytes);
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s ace_dit_hp.safetensors dit_golden.npz\n", argv[0]);
        return 2;
    }
    std::vector<uint8_t> zip, np_p, np_l, np_m, np_n, np_ref;
    if (!read_file(argv[2], zip) ||
        !zip_member(zip, "prompt_emb", np_p) ||
        !zip_member(zip, "lyric_emb", np_l) ||
        !zip_member(zip, "music_tokens", np_m) ||
        !zip_member(zip, "noise", np_n) ||
        !zip_member(zip, "reference_latent", np_ref)) {
        std::fprintf(stderr, "failed reading %s\n", argv[2]);
        return 2;
    }
    std::vector<float> prompt_emb, lyric_emb, noise, ref_lat;
    std::vector<int64_t> music_tokens;
    std::vector<size_t> sp, sl, sm, sn, sref;
    if (!parse_npy(np_p, prompt_emb, sp) || !parse_npy(np_l, lyric_emb, sl) ||
        !parse_npy(np_m, music_tokens, sm) || !parse_npy(np_n, noise, sn) ||
        !parse_npy(np_ref, ref_lat, sref)) {
        std::fprintf(stderr, "failed parsing npy members\n");
        return 2;
    }
    const size_t P = prompt_emb.size() / 1024;
    const size_t L = lyric_emb.size() / 1024;
    const size_t S = music_tokens.size();
    std::printf("Loaded dit_golden: P=%zu L=%zu S=%zu\n", P, L, S);

    HaloDitEngine* eng = halo_dit_create(argv[1]);
    if (!eng) {
        std::fprintf(stderr, "halo_dit_create failed\n");
        return 1;
    }
    HaloDitInput inp{prompt_emb.data(), P, lyric_emb.data(), L, music_tokens.data(), noise.data(), S, 15};
    std::vector<float> out_lat(S * 128);

    // Warmup
    if (halo_dit_generate_window(eng, &inp, out_lat.data()) != 0) {
        std::fprintf(stderr, "warmup failed\n");
        halo_dit_destroy(eng);
        return 1;
    }
    // Timed run
    const auto t0 = std::chrono::steady_clock::now();
    if (halo_dit_generate_window(eng, &inp, out_lat.data()) != 0) {
        std::fprintf(stderr, "timed run failed\n");
        halo_dit_destroy(eng);
        return 1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();

    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < ref_lat.size(); ++i) {
        const double a = ref_lat[i], b = out_lat[i];
        dot += a * b; na += a * a; nb += b * b;
        diff2 += (a - b) * (a - b);
    }
    const double cos_sim = dot / std::sqrt(na * nb);
    const double snr = (diff2 == 0.0) ? INFINITY : 10.0 * std::log10(na / diff2);
    std::printf("DiT 768-frame (16 NFE AB3): %.3f s | latent_cos=%.6f | latent_snr=%.2f dB\n",
                sec, cos_sim, snr);
    halo_dit_destroy(eng);
    return (cos_sim >= 0.998 && snr >= 35.0) ? 0 : 1;
}
