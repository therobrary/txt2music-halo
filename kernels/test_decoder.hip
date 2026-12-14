#include "halo_music.h"

#include <zlib.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {
uint16_t u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(p[1] << 8);
}
uint32_t u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

bool read_file(const char* path, std::vector<uint8_t>& bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0) return false;
    bytes.resize(static_cast<size_t>(size));
    in.seekg(0, std::ios::beg);
    return bytes.empty() || static_cast<bool>(in.read(reinterpret_cast<char*>(bytes.data()), size));
}

bool zip_member(const std::vector<uint8_t>& zip, const std::string& wanted,
                std::vector<uint8_t>& output) {
    if (zip.size() < 22) return false;
    size_t eocd = zip.size() - 22;
    const size_t min_pos = zip.size() > 65557 ? zip.size() - 65557 : 0;
    while (eocd > min_pos && u32(zip.data() + eocd) != 0x06054b50U) --eocd;
    if (u32(zip.data() + eocd) != 0x06054b50U) return false;
    const uint16_t entries = u16(zip.data() + eocd + 10);
    size_t pos = u32(zip.data() + eocd + 16);
    for (uint16_t n = 0; n < entries; ++n) {
        if (pos + 46 > zip.size() || u32(zip.data() + pos) != 0x02014b50U) return false;
        const uint16_t method = u16(zip.data() + pos + 10);
        const uint32_t compressed = u32(zip.data() + pos + 20);
        const uint32_t uncompressed = u32(zip.data() + pos + 24);
        const uint16_t name_len = u16(zip.data() + pos + 28);
        const uint16_t extra_len = u16(zip.data() + pos + 30);
        const uint16_t comment_len = u16(zip.data() + pos + 32);
        const uint32_t local_offset = u32(zip.data() + pos + 42);
        if (pos + 46U + name_len + extra_len + comment_len > zip.size()) return false;
        const std::string name(reinterpret_cast<const char*>(zip.data() + pos + 46), name_len);
        if (name == wanted || name == wanted + ".npy") {
            if (local_offset + 30U > zip.size() || u32(zip.data() + local_offset) != 0x04034b50U) return false;
            const size_t data_pos = local_offset + 30U + u16(zip.data() + local_offset + 26) +
                                    u16(zip.data() + local_offset + 28);
            if (data_pos + compressed > zip.size()) return false;
            output.resize(uncompressed);
            if (method == 0) {
                if (compressed != uncompressed) return false;
                std::memcpy(output.data(), zip.data() + data_pos, uncompressed);
                return true;
            }
            if (method != 8) return false;
            z_stream stream{};
            stream.next_in = const_cast<Bytef*>(zip.data() + data_pos);
            stream.avail_in = compressed;
            stream.next_out = output.data();
            stream.avail_out = uncompressed;
            if (inflateInit2(&stream, -MAX_WBITS) != Z_OK) return false;
            const int result = inflate(&stream, Z_FINISH);
            inflateEnd(&stream);
            return result == Z_STREAM_END && stream.total_out == uncompressed;
        }
        pos += 46U + name_len + extra_len + comment_len;
    }
    return false;
}

bool parse_npy_f32(const std::vector<uint8_t>& npy, std::vector<float>& values,
                   std::vector<size_t>& shape) {
    if (npy.size() < 10 || std::memcmp(npy.data(), "\x93NUMPY", 6) != 0) return false;
    const uint8_t major = npy[6];
    const size_t header_len = major == 1 ? u16(npy.data() + 8) : u32(npy.data() + 8);
    const size_t prefix = major == 1 ? 10 : 12;
    if (prefix + header_len > npy.size()) return false;
    const std::string header(reinterpret_cast<const char*>(npy.data() + prefix), header_len);
    if (header.find("<f4") == std::string::npos && header.find("=f4") == std::string::npos) return false;
    const size_t tuple = header.find("'shape'");
    if (tuple == std::string::npos) return false;
    const size_t left = header.find('(', tuple), right = header.find(')', left);
    if (left == std::string::npos || right == std::string::npos) return false;
    size_t i = left + 1;
    while (i < right) {
        while (i < right && (header[i] == ' ' || header[i] == ',')) ++i;
        if (i == right) break;
        size_t dim = 0;
        if (header[i] < '0' || header[i] > '9') return false;
        while (i < right && header[i] >= '0' && header[i] <= '9') dim = dim * 10 + static_cast<size_t>(header[i++] - '0');
        shape.push_back(dim);
    }
    size_t count = 1;
    for (size_t dim : shape) count *= dim;
    const size_t data_pos = prefix + header_len;
    if (data_pos + count * sizeof(float) != npy.size()) return false;
    values.resize(count);
    std::memcpy(values.data(), npy.data() + data_pos, count * sizeof(float));
    return true;
}

bool load_npz_f32(const char* path, const char* member, std::vector<float>& values,
                  std::vector<size_t>& shape) {
    std::vector<uint8_t> zip, npy;
    return read_file(path, zip) && zip_member(zip, member, npy) && parse_npy_f32(npy, values, shape);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s DECODER.safetensors dit_golden.npz reference_pcm_f32.npy\n", argv[0]);
        return 2;
    }
    std::vector<float> latent, golden;
    std::vector<size_t> latent_shape, pcm_shape;
    if (!load_npz_f32(argv[2], "reference_latent", latent, latent_shape) ||
        latent_shape != std::vector<size_t>{768, 128}) {
        std::fprintf(stderr, "could not load expected F32 reference_latent [768,128] from %s\n", argv[2]);
        return 2;
    }
    std::vector<uint8_t> pcm_npy;
    if (!read_file(argv[3], pcm_npy) || !parse_npy_f32(pcm_npy, golden, pcm_shape) ||
        pcm_shape != std::vector<size_t>{1474560, 2}) {
        std::fprintf(stderr, "could not load expected F32 golden PCM [1474560,2] from %s\n", argv[3]);
        return 2;
    }
    HaloStatus status{};
    HaloDecoder* decoder = halo_decoder_create(argv[1], &status);
    if (decoder == nullptr) {
        std::fprintf(stderr, "decoder initialization failed (%d): %s\n", status.code, status.message);
        return 1;
    }
    std::vector<float> pcm(golden.size());
    if (halo_decoder_decode(decoder, latent.data(), 768, pcm.data(), pcm.size(), &status) != 0) {
        std::fprintf(stderr, "warmup failed (%d): %s\n", status.code, status.message);
        halo_decoder_destroy(decoder);
        return 1;
    }
    const auto begin = std::chrono::steady_clock::now();
    if (halo_decoder_decode(decoder, latent.data(), 768, pcm.data(), pcm.size(), &status) != 0) {
        std::fprintf(stderr, "timed decode failed (%d): %s\n", status.code, status.message);
        halo_decoder_destroy(decoder);
        return 1;
    }
    const auto end = std::chrono::steady_clock::now();
    double signal = 0.0, noise = 0.0;
    for (size_t i = 0; i < golden.size(); ++i) {
        const double ref = golden[i];
        const double delta = static_cast<double>(pcm[i]) - ref;
        signal += ref * ref;
        noise += delta * delta;
    }
    const double snr = noise == 0.0 ? INFINITY : 10.0 * std::log10(signal / noise);
    const double seconds = std::chrono::duration<double>(end - begin).count();
    std::printf("SNR vs FP32 golden: %.3f dB\nwall-clock for 768 frames: %.6f s\n", snr, seconds);
    halo_decoder_destroy(decoder);
    return snr >= 50.0 ? 0 : 1;
}
