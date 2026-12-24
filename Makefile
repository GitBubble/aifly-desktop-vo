# SPDX-License-Identifier: MIT
CC ?= gcc
CFLAGS ?= -O2 -Wall -Wextra -std=gnu11
LDFLAGS ?=
LDLIBS := -lot_hdmi -lsecurec

BUILD_DIR := build
TARGET := $(BUILD_DIR)/aifly-desktop-vo
GUARD_LIB := $(BUILD_DIR)/libaifly_vo_guard.so
PURE_TEST := $(BUILD_DIR)/npu_pure_test
PREFIX ?= /usr/local
VERSION ?= v1.1.0

.PHONY: all clean install uninstall package status examples

all: $(TARGET) $(GUARD_LIB) $(PURE_TEST)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TARGET): src/aifly_desktop_vo.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS) $(LDLIBS)

$(GUARD_LIB): src/aifly_vo_guard.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -fPIC -shared -o $@ $< -ldl

$(PURE_TEST): src/npu_pure_test.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $@ $< \
		-L/usr/lib/svp_npu -Wl,-rpath,/usr/lib/svp_npu -Wl,--allow-shlib-undefined \
		-Wl,--no-as-needed -lsvp_acl -lprotobuf-c -lss_mpi -lss_voice_engine \
		-lss_upvqe -lss_dnvqe -lot_sys -lot_base -lot_osal -lot_irq -lsecurec \
		-lm -lpthread -ldl

install: all
	install -m 0755 $(TARGET) $(PREFIX)/bin/aifly-desktop-vo
	install -m 0755 $(GUARD_LIB) $(PREFIX)/lib/libaifly_vo_guard.so
	install -m 0755 scripts/aifly-npu-run $(PREFIX)/bin/aifly-npu-run
	install -m 0755 scripts/aifly-desktop-switch $(PREFIX)/bin/aifly-desktop-switch

uninstall:
	bash scripts/uninstall.sh

package:
	bash scripts/package.sh $(VERSION)

status:
	bash scripts/aifly-desktop-switch status

examples:
	bash examples/modelzoo/build.sh

clean:
	rm -rf $(BUILD_DIR) dist
