ROCM_PATH ?= /usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel
HIPCC ?= hipcc
AR ?= ar
ARCH ?= gfx1151
HIPFLAGS ?= --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Wno-unused-value -Werror -I$(ROCM_PATH)/include
LDFLAGS ?= -L$(ROCM_PATH)/lib -lhipblaslt -lamdhip64 -lz

.PHONY: all clean
all: libhalo_music.a test_decoder test_lm test_dit test_yue2_vae test_yue2

audio_decoder.o: audio_decoder.hip halo_music.h safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

lm_ops.o: lm_ops.hip
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

lm_engine.o: lm_engine.hip halo_lm.h safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

dit_engine.o: dit_engine.hip halo_dit.h safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

text_encoder.o: text_encoder.hip halo_text_enc.h safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

yue2_vae.o: yue2_vae.hip halo_yue2_vae.h safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

yue2_engine.o: yue2_engine.hip halo_yue2.h safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_decoder.o: test_decoder.hip halo_music.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_lm.o: test_lm.hip halo_lm.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_dit.o: test_dit.hip halo_dit.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_yue2_vae.o: test_yue2_vae.hip halo_yue2_vae.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_yue2.o: test_yue2.hip halo_yue2.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

libhalo_music.a: audio_decoder.o lm_engine.o dit_engine.o text_encoder.o yue2_vae.o yue2_engine.o lm_ops.o
	$(AR) rcs $@ $^

test_decoder: test_decoder.o libhalo_music.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

test_lm: test_lm.o libhalo_music.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

test_dit: test_dit.o libhalo_music.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

test_yue2_vae: test_yue2_vae.o libhalo_music.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

test_yue2: test_yue2.o libhalo_music.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

clean:
	rm -f *.o *.a test_decoder test_lm test_dit test_yue2_vae test_yue2
