#!/bin/bash
script_dir="$(cd "$(dirname "$0")" && pwd)"
cd "$script_dir/.."
bash "$script_dir/common-scripts/clone_if_not_found.sh" "https://github.com/LeelaChessZero/lc0.git" "lc0"
bash "$script_dir/common-scripts/install_homebrew.sh"

brew install meson ninja python3 zlib gcc
cd lc0 && mkdir -p build && cd build
meson setup --buildtype=release ..
ninja

# reference: https://lczero.org/dev/wiki/best-nets-for-lc0/
wget  -nc --tries=10 -P . https://storage.lczero.org/files/networks-contrib/t1-512x15x8h-distilled-swa-3395000.pb.gz
