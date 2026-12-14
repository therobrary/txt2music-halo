#include "halo_yue2.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

template <typename T>
static bool load_npy(const char* path, std::vector<T>& out, std::vector<size_t>& shape) {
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
    size_t p1 = hdr.find('('), p2 = hdr.find(')', p1);
    std::string s = hdr.substr(p1 + 1, p2 - p1 - 1);
    shape.clear();
    size_t pos = 0, total = 1;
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
    f.read(reinterpret_cast<char*>(out.data()), total * sizeof(T));
    return f.good();
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <ar.safetensors> <nar.safetensors> <golden_dir> <nar_steps>\n", argv[0]);
        return 1;
    }
    std::string gdir = argv[3];
    int nar_steps = std::atoi(argv[4]);

    auto t0 = std::chrono::steady_clock::now();
    HaloYue2Engine* eng = halo_yue2_create(argv[1], argv[2], 8192);
    if (!eng) return 1;
    auto t1 = std::chrono::steady_clock::now();
    std::printf("Loaded YuE2 engine in %.2fs\n", std::chrono::duration<double>(t1 - t0).count());

    // 1. AR prefill parity
    std::vector<int64_t> ids64;
    std::vector<float> ref_logits;
    std::vector<size_t> sh;
    if (!load_npy((gdir + "/ar_input_ids.npy").c_str(), ids64, sh) ||
        !load_npy((gdir + "/ar_prefill_logits.npy").c_str(), ref_logits, sh)) {
        std::fprintf(stderr, "Failed loading AR golden files\n");
        return 1;
    }
    std::vector<int32_t> ids32(ids64.begin(), ids64.end());
    if (halo_yue2_prefill(eng, ids32.data(), (int)ids32.size()) != 0) return 1;
    std::vector<float> logits(ref_logits.size());
    if (halo_yue2_copy_logits(eng, logits.data(), (int)logits.size()) != 0) return 1;

    std::vector<int> idx(ref_logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 64, idx.end(),
                      [&](int a, int b) { return ref_logits[a] > ref_logits[b]; });
    double dot = 0, nr = 0, nt = 0;
    for (int i = 0; i < 64; ++i) {
        double r = ref_logits[idx[i]], t = logits[idx[i]];
        dot += r * t; nr += r * r; nt += t * t;
    }
    double top64_cos = dot / (std::sqrt(nr) * std::sqrt(nt) + 1e-18);
    int am_ref = idx[0];
    int am_got = (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::printf("AR prefill (%zu tok): top64_cos=%.6f argmax_ref=%d argmax_got=%d match=%s\n",
                ids32.size(), top64_cos, am_ref, am_got, (am_ref == am_got ? "YES" : "NO"));

    // 2. AR semantic decode benchmark (restricted 32769 vocab: MUSIC_END + 32768 codecs)
    halo_yue2_set_vocab_range(eng, 151852, 32769);
    std::vector<float> sub_logits(32769);
    int pos = (int)ids32.size();
    int cur = am_got;
    // Warmup 2 steps (triggers HIP Graph capture)
    for (int i = 0; i < 2; ++i) {
        if (halo_yue2_decode_step(eng, cur, pos++) != 0) return 1;
        if (halo_yue2_copy_logits(eng, sub_logits.data(), 32769) != 0) return 1;
    }
    auto td0 = std::chrono::steady_clock::now();
    const int n_bench = 128;
    for (int i = 0; i < n_bench; ++i) {
        if (halo_yue2_decode_step(eng, cur, pos++) != 0) return 1;
        if (halo_yue2_copy_logits(eng, sub_logits.data(), 32769) != 0) return 1;
        cur = 151852 + (int)(std::max_element(sub_logits.begin(), sub_logits.end()) - sub_logits.begin());
    }
    auto td1 = std::chrono::steady_clock::now();
    double dec_s = std::chrono::duration<double>(td1 - td0).count();
    std::printf("AR semantic decode (%d tok, HIP Graph): %.3fs = %.2f tok/s\n", n_bench, dec_s, n_bench / dec_s);

    // 3. NAR flow-matching parity & speed
    std::vector<int64_t> nar_ar64;
    std::vector<float> noise, ref_lat;
    std::vector<size_t> nsh;
    if (!load_npy((gdir + "/nar_ar_tokens.npy").c_str(), nar_ar64, sh) ||
        !load_npy((gdir + "/nar_noise.npy").c_str(), noise, nsh) ||
        !load_npy((gdir + "/nar_latent_32mid.npy").c_str(), ref_lat, sh)) {
        std::fprintf(stderr, "Failed loading NAR golden files\n");
        return 1;
    }
    // Test AR prefill logits & NAR velocity!
    std::vector<int32_t> nar_ar32(nar_ar64.begin(), nar_ar64.end());
    int frames = (int)nsh[0];
    std::vector<float> lat(ref_lat.size());
    auto tn0 = std::chrono::steady_clock::now();
    if (halo_yue2_nar_synthesize(eng, nar_ar32.data(), (int)nar_ar32.size(),
                                 noise.data(), frames, nar_steps, 0, lat.data()) != 0) return 1;
    auto tn1 = std::chrono::steady_clock::now();
    double nar_s = std::chrono::duration<double>(tn1 - tn0).count();

    // Check finite values & print sample
    int n_nan = 0;
    for (size_t i = 0; i < lat.size(); ++i) if (!std::isfinite(lat[i])) ++n_nan;
    if (n_nan > 0) std::printf("WARNING: %d/%zu non-finite latents! first4=%.4f %.4f %.4f %.4f\n",
                               n_nan, lat.size(), lat[0], lat[1], lat[2], lat[3]);
    double ndot = 0, nnr = 0, nnt = 0, nerr = 0;
    for (size_t i = 0; i < ref_lat.size(); ++i) {
        double r = ref_lat[i], t = lat[i];
        ndot += r * t; nnr += r * r; nnt += t * t;
        double d = r - t; nerr += d * d;
    }
    double lcos = ndot / (std::sqrt(nnr) * std::sqrt(nnt) + 1e-18);
    double lsnr = 10.0 * std::log10(std::max(nnr, 1e-18) / std::max(nerr, 1e-18));
    std::printf("NAR synthesize (%d frames, %d steps = %d NFE): %.3fs, cos=%.6f, SNR=%.2f dB\n",
                frames, nar_steps, 2 * nar_steps, nar_s, lcos, lsnr);

    halo_yue2_destroy(eng);
    return (top64_cos > 0.998 && lcos > 0.995) ? 0 : 1;
}
