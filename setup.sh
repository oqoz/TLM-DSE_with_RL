#!/bin/bash

set -e

SYSTEMC_VERSION="2.3.3"
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
INSTALL_DIR="$PROJECT_ROOT/.systemc"
TMP_DIR="$PROJECT_ROOT/.systemc_build"

ensure_runtime_links() {
    local libdir=""
    for candidate in "$INSTALL_DIR/lib-linux64" "$INSTALL_DIR/lib64" "$INSTALL_DIR/lib-linux" "$INSTALL_DIR/lib"; do
        if [ -d "$candidate" ] && compgen -G "$candidate/libsystemc-*.so" > /dev/null; then
            libdir="$candidate"
            break
        fi
    done

    if [ -z "$libdir" ]; then
        return
    fi

    local versioned
    versioned="$(basename "$(find "$libdir" -maxdepth 1 -type f -name 'libsystemc-*.so' | sort | head -n 1)")"
    if [ -z "$versioned" ]; then
        return
    fi

    ln -sfn "$versioned" "$libdir/libsystemc.so"
    ln -sfn "$versioned" "$libdir/libsystemc.so.2.3"
}

if [ -f "$INSTALL_DIR/include/systemc.h" ]; then
    echo "SystemC already installed at $INSTALL_DIR"
    ensure_runtime_links
    exit 0
fi

for tool in g++ make wget; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "ERROR: $tool not found."
        echo "Install dependencies with:"
        echo "  sudo apt-get install build-essential wget"
        exit 1
    fi
done

mkdir -p "$TMP_DIR"
cd "$TMP_DIR"

ARCHIVE="systemc-${SYSTEMC_VERSION}.tar.gz"
if [ ! -f "$ARCHIVE" ]; then
    echo "Downloading SystemC ${SYSTEMC_VERSION}..."
    wget -q --show-progress -O "$ARCHIVE" \
        "https://github.com/accellera-official/systemc/archive/refs/tags/${SYSTEMC_VERSION}.tar.gz" || {
        echo "Download failed."
        exit 1
    }
fi

echo "Extracting..."
tar -xzf "$ARCHIVE"

SRC_DIR="$TMP_DIR/systemc-${SYSTEMC_VERSION}"
cd "$SRC_DIR"
mkdir -p objdir && cd objdir

echo "Configuring..."
../configure --prefix="$INSTALL_DIR" CXXFLAGS="-std=c++14" --disable-async-updates \
    > configure.log 2>&1 || {
    echo "Configure failed. See $TMP_DIR/systemc-${SYSTEMC_VERSION}/objdir/configure.log"
    exit 1
}

echo "Building..."
make -j"$(nproc)" > make.log 2>&1 || {
    echo "Build failed. See $TMP_DIR/systemc-${SYSTEMC_VERSION}/objdir/make.log"
    exit 1
}

echo "Installing to $INSTALL_DIR..."
make install > install.log 2>&1 || {
    echo "Install failed."
    exit 1
}

if [ -f "$INSTALL_DIR/include/systemc.h" ]; then
    ensure_runtime_links
    echo "SystemC installed successfully at $INSTALL_DIR"
    rm -rf "$TMP_DIR"
else
    echo "Installation verification failed."
    exit 1
fi
