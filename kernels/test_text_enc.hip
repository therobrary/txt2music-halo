#include "halo_text_enc.h"

#include <zlib.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
    const std::streamoff size = in.tellg();
    if (size < 0) return false;
    out.resize(static_cast<size_t>(size));
    in.seekg(0, std::ios::beg);
    return out.empty() || static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), size));
}
bool zip_member(const std::vector<uint8_t>& zip, const std::string& wanted, std::vector<uint8_t>& out) {
    if (zip.size() < 22) return false;
    size_t eocd = zip.size() - 22;
    const size_t min_pos = zip.size() > 65557 ? zip.size() - 65557 : 0;
    while (eocd > min_pos && u32(zip.data() + eocd) != 0x06054b50U) --eocd;
    if (u32(zip.data() + eocd) != 0x06054b50U) return false;
    const uint16_t entries = u16(zip.data() + eocd + 10);
    size_t pos = u32(zip.data() + eocd + 16);
    for (uint16_t entry = 0; entry < entries; ++entry) {
        if (pos + 46 > zip.size()) return false;
        const uint16_t method = u16(zip.data() + pos + 10);
        const uint32_t comp = u32(zip.data() + pos + 20), uncomp = u32(zip.data() + pos + 24);
        const uint16_t nlen = u16(zip.data() + pos + 28), elen = u16(zip.data() + pos + 30), clen = u16(zip.data() + pos + 32);
        const uint32_t local = u32(zip.data() + pos + 42);
        if (pos + 46U + nlen + elen + clen > zip.size()) return false;
        const std::string name(reinterpret_cast<const char*>(zip.data() + pos + 46), nlen);
        if (name == wanted || name == wanted + ".npy") {
            if (local + 30U > zip.size()) return false;
            const size_t data = local + 30U + u16(zip.data() + local + 26) + u16(zip.data() + local + 28);
            if (data + comp > zip.size()) return false;
            out.resize(uncomp);
            if (method == 0) { if (comp != uncomp) return false; std::memcpy(out.data(), zip.data() + data, uncomp); return true; }
            if (method != 8) return false;
            z_stream zs{};
            zs.next_in = const_cast<Bytef*>(zip.data() + data); zs.avail_in = comp;
            zs.next_out = out.data(); zs.avail_out = uncomp;
            if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) return false;
            const int result = inflate(&zs, Z_FINISH);
            inflateEnd(&zs);
            return result == Z_STREAM_END && zs.total_out == uncomp;
        }
        pos += 46U + nlen + elen + clen;
    }
    return false;
}
bool parse_f32(const std::vector<uint8_t>& npy, std::vector<float>& values, size_t& rows) {
    if (npy.size() < 10 || std::memcmp(npy.data(), "\x93NUMPY", 6) != 0) return false;
    const size_t prefix = npy[6] == 1 ? 10 : 12;
    const size_t hlen = npy[6] == 1 ? u16(npy.data() + 8) : u32(npy.data() + 8);
    if (prefix + hlen > npy.size()) return false;
    const std::string hdr(reinterpret_cast<const char*>(npy.data() + prefix), hlen);
    if (hdr.find("'<f4'") == std::string::npos && hdr.find("\"<f4\"") == std::string::npos &&
        hdr.find("'=f4'") == std::string::npos) return false;
    const size_t shp = hdr.find("'shape'");
    const size_t left = hdr.find('(', shp), right = hdr.find(')', left);
    if (left == std::string::npos || right == std::string::npos) return false;
    const size_t comma = hdr.find(',', left);
    if (comma == std::string::npos || std::strstr(hdr.c_str() + comma, "1024") == nullptr) return false;
    rows = 0;
    for (size_t i = left + 1; i < comma; ++i) if (hdr[i] >= '0' && hdr[i] <= '9') rows = rows * 10 + static_cast<size_t>(hdr[i] - '0');
    const size_t data = prefix + hlen;
    if ((npy.size() - data) % sizeof(float) || (npy.size() - data) / sizeof(float) != rows * 1024) return false;
    values.resize(rows * 1024);
    std::memcpy(values.data(), npy.data() + data, values.size() * sizeof(float));
    return true;
}
bool read_ids(const char* path, int rows, std::vector<int32_t>& ids) {
    std::vector<uint8_t> bytes;
    if (!read_file(path, bytes) || bytes.size() != static_cast<size_t>(rows) * sizeof(int32_t)) return false;
    ids.resize(static_cast<size_t>(rows));
    std::memcpy(ids.data(), bytes.data(), bytes.size());
    return true;
}
double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { dot += static_cast<double>(a[i]) * b[i]; aa += static_cast<double>(a[i]) * a[i]; bb += static_cast<double>(b[i]) * b[i]; }
    return dot / std::sqrt(aa * bb);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s ace_dit_hp.safetensors dit_golden.npz prompt_ids_i32.bin lyrics_ids_i32.bin\n", argv[0]);
        return 2;
    }
    std::vector<uint8_t> zip, np_prompt, np_lyrics;
    std::vector<float> golden_prompt, golden_lyrics;
    size_t p_rows = 0, l_rows = 0;
    if (!read_file(argv[2], zip) || !zip_member(zip, "prompt_emb", np_prompt) || !zip_member(zip, "lyric_emb", np_lyrics) ||
        !parse_f32(np_prompt, golden_prompt, p_rows) || !parse_f32(np_lyrics, golden_lyrics, l_rows)) {
        std::fprintf(stderr, "failed reading prompt_emb/lyric_emb from %s\n", argv[2]); return 2;
    }
    std::vector<int32_t> prompt_ids, lyrics_ids;
    if (p_rows > 2048 || l_rows > 2048 || !read_ids(argv[3], static_cast<int>(p_rows), prompt_ids) ||
        !read_ids(argv[4], static_cast<int>(l_rows), lyrics_ids)) {
        std::fprintf(stderr, "token ID files must contain exactly one little-endian int32 per golden row\n"); return 2;
    }
    HaloTextEncoder* enc = halo_text_enc_create(argv[1]);
    if (!enc) { std::fprintf(stderr, "halo_text_enc_create failed\n"); return 1; }
    std::vector<float> prompt_out(golden_prompt.size()), lyrics_out(golden_lyrics.size());
    const auto start = std::chrono::steady_clock::now();
    if (halo_text_enc_encode_prompt(enc, prompt_ids.data(), static_cast<int>(p_rows), prompt_out.data()) != 0 ||
        halo_text_enc_encode_lyrics(enc, lyrics_ids.data(), static_cast<int>(l_rows), lyrics_out.data()) != 0) {
        std::fprintf(stderr, "text encoder execution failed\n"); halo_text_enc_destroy(enc); return 1;
    }
    const auto finish = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(finish - start).count();
    const double p_cos = cosine(golden_prompt, prompt_out), l_cos = cosine(golden_lyrics, lyrics_out);
    std::printf("prompt_emb_cos=%.6f lyric_emb_cos=%.6f encode_ms=%.3f\n", p_cos, l_cos, elapsed_ms);
    halo_text_enc_destroy(enc);
    return p_cos >= 0.999 && l_cos >= 0.999 ? 0 : 1;
}
