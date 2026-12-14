#include "halo_yue2_vae.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static bool load_npy_f32(const char* path, std::vector<float>& out, std::vector<size_t>& shape) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[6];
    f.read(magic, 6);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
    uint8_t maj = 0, min = 0;
    f.read(reinterpret_cast<char*>(&maj), 1);
    f.read(reinterpret_cast<char*>(&min), 1);
    uint32_t hlen = 0;
    if (maj == 1) {
        uint16_t h16 = 0;
        f.read(reinterpret_cast<char*>(&h16), 2);
        hlen = h16;
    } else {
        f.read(reinterpret_cast<char*>(&hlen), 4);
    }
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), hlen);
    size_t p1 = hdr.find('(');
    size_t p2 = hdr.find(')', p1);
    std::string s = hdr.substr(p1 + 1, p2 - p1 - 1);
    shape.clear();
    size_t pos = 0;
    size_t total = 1;
    while (pos < s.size()) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == ',')) ++pos;
        if (pos >= s.size()) break;
        size_t end = pos;
        while (end < s.size() && s[end] >= '0' && s[end] <= '9') ++end;
        size_t d = std::stoull(s.substr(pos, end - pos));
        shape.push_back(d);
        total *= d;
        pos = end;
    }
    out.resize(total);
    f.read(reinterpret_cast<char*>(out.data()), total * sizeof(float));
    return f.good();
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <yue2_vae_fp16.safetensors> <nar_latent_32mid.npy> <vae_pcm_fp32.npy>\n", argv[0]);
        return 1;
    }
    std::vector<float> lat, ref_ct;
    std::vector<size_t> lat_sh, ref_sh;
    if (!load_npy_f32(argv[2], lat, lat_sh) || !load_npy_f32(argv[3], ref_ct, ref_sh)) {
        std::fprintf(stderr, "Failed loading golden npy files\n");
        return 1;
    }
    size_t frames = lat_sh[0];
    size_t ref_L = ref_sh[1];
    std::printf("Loaded latents [%zu, %zu], golden PCM [2, %zu]\n", frames, lat_sh[1], ref_L);

    auto t0 = std::chrono::steady_clock::now();
    HaloYue2Vae* vae = halo_yue2_vae_create(argv[1]);
    if (!vae) return 1;
    auto t1 = std::chrono::steady_clock::now();
    std::printf("Loaded yue2_vae_fp16 in %.2fs\n", std::chrono::duration<double>(t1 - t0).count());

    std::vector<float> pcm(2 * frames * 1920);
    size_t out_L = 0;
    // Warmup + timed run
    if (halo_yue2_vae_decode(vae, lat.data(), frames, pcm.data(), &out_L) != 0) return 1;
    auto t2 = std::chrono::steady_clock::now();
    if (halo_yue2_vae_decode(vae, lat.data(), frames, pcm.data(), &out_L) != 0) return 1;
    auto t3 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t3 - t2).count();

    size_t L = std::min(out_L, ref_L);
    double sig = 0.0, err = 0.0, max_e = 0.0;
    for (size_t i = 0; i < L; ++i) {
        for (int c = 0; c < 2; ++c) {
            double r = ref_ct[c * ref_L + i];
            double t = pcm[i * 2 + c];
            sig += r * r;
            double d = r - t;
            err += d * d;
            if (std::fabs(d) > max_e) max_e = std::fabs(d);
        }
    }
    double snr = 10.0 * std::log10(std::max(sig, 1e-18) / std::max(err, 1e-18));
    std::printf("YUE2 VAE decode (%zu frames -> %zu samples): %.3fs (%.2fx RTF), SNR=%.2f dB, max_err=%.6f\n",
                frames, out_L, dt, dt / (out_L / 48000.0), snr, max_e);
    halo_yue2_vae_destroy(vae);
    return (snr >= 40.0) ? 0 : 1;
}
