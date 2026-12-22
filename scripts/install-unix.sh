#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
DO_INSTALL=0
PREFIX="${PREFIX:-$HOME/.local}"

for arg in "$@"; do
  case "$arg" in
    --install) DO_INSTALL=1 ;;
    --prefix=*) PREFIX="${arg#*=}" ;;
    -h|--help)
      cat <<'EOF'
Usage: ./scripts/install-unix.sh [OPTIONS]

Builds the zero-crate Pure-Rust NanoJSLLM shell binary and C/C++ shared/static SDK
for Linux (x86_64/ARM64, X11/Wayland/WSL2/Headless), macOS (Apple Silicon/Intel), and BSD.

Options:
  --install         Install binary, libraries, headers, runtime files, and Linux .desktop launcher
  --prefix=<DIR>    Install prefix (default: $HOME/.local; e.g. /usr/local)
  -h, --help        Show this help
EOF
      exit 0
      ;;
    *)
      echo "[Error] Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

if ! command -v cargo >/dev/null 2>&1; then
  echo "[Error] Rust toolchain (cargo) not found." >&2
  echo "Install via: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh" >&2
  exit 1
fi

echo "[NanoJSLLM] Building release binaries for ${OS_NAME} (${ARCH_NAME})..."
cargo build --release --manifest-path "${ROOT_DIR}/shell/Cargo.toml"

TARGET_DIR="${ROOT_DIR}/shell/target/release"
BIN_SRC="${TARGET_DIR}/nanojsllm-shell"
STATIC_SRC="${TARGET_DIR}/libnanojsllm.a"

if [ "$OS_NAME" = "Darwin" ]; then
  SHARED_NAME="libnanojsllm.dylib"
else
  SHARED_NAME="libnanojsllm.so"
fi
SHARED_SRC="${TARGET_DIR}/${SHARED_NAME}"

cp -f "${BIN_SRC}" "${ROOT_DIR}/nanojsllm-shell"
chmod +x "${ROOT_DIR}/nanojsllm-shell"
if [ -f "${SHARED_SRC}" ]; then
  cp -f "${SHARED_SRC}" "${ROOT_DIR}/${SHARED_NAME}"
fi
if [ -f "${STATIC_SRC}" ]; then
  cp -f "${STATIC_SRC}" "${ROOT_DIR}/libnanojsllm.a"
fi

echo "[NanoJSLLM] Built:"
echo "  Binary : ${ROOT_DIR}/nanojsllm-shell"
[ -f "${ROOT_DIR}/${SHARED_NAME}" ] && echo "  Shared : ${ROOT_DIR}/${SHARED_NAME}"
[ -f "${ROOT_DIR}/libnanojsllm.a" ] && echo "  Static : ${ROOT_DIR}/libnanojsllm.a"
echo "  Header : ${ROOT_DIR}/shell/include/nanojsllm.h"

echo "[NanoJSLLM] Running smoke test..."
"${ROOT_DIR}/nanojsllm-shell" --smoke-test

if [ "$DO_INSTALL" -eq 1 ]; then
  SHARE_DIR="${PREFIX}/share/nanojsllm"
  mkdir -p "${PREFIX}/bin" "${PREFIX}/lib" "${PREFIX}/include" "${SHARE_DIR}/scripts"
  install -m 755 "${BIN_SRC}" "${PREFIX}/bin/nanojsllm-shell"
  [ -f "${SHARED_SRC}" ] && install -m 755 "${SHARED_SRC}" "${PREFIX}/lib/${SHARED_NAME}"
  [ -f "${STATIC_SRC}" ] && install -m 644 "${STATIC_SRC}" "${PREFIX}/lib/libnanojsllm.a"
  install -m 644 "${ROOT_DIR}/shell/include/nanojsllm.h" "${PREFIX}/include/nanojsllm.h"

  for f in nanojsllm.js i18n.js package.json index.html studio.html editor.html embed-kit.js; do
    [ -f "${ROOT_DIR}/${f}" ] && install -m 644 "${ROOT_DIR}/${f}" "${SHARE_DIR}/${f}"
  done
  for sf in nano-daemon.mjs build.mjs; do
    [ -f "${ROOT_DIR}/scripts/${sf}" ] && install -m 644 "${ROOT_DIR}/scripts/${sf}" "${SHARE_DIR}/scripts/${sf}"
  done

  if [ "$OS_NAME" = "Linux" ]; then
    ICON_DIR="${PREFIX}/share/icons/hicolor/256x256/apps"
    APP_DIR="${PREFIX}/share/applications"
    mkdir -p "${ICON_DIR}" "${APP_DIR}"
    if [ -f "${ROOT_DIR}/shell/assets/nanojsllm.png" ]; then
      install -m 644 "${ROOT_DIR}/shell/assets/nanojsllm.png" "${ICON_DIR}/nanojsllm.png"
    fi
    cat > "${APP_DIR}/nanojsllm.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=NanoJSLLM
Comment=Zero-dependency Local LLM Runtime & Dedicated Engine
Exec=${PREFIX}/bin/nanojsllm-shell --runtime-dir ${SHARE_DIR}
Icon=nanojsllm
Terminal=false
Categories=Development;Science;Utility;
EOF
    echo "[NanoJSLLM] Installed Linux desktop launcher: ${APP_DIR}/nanojsllm.desktop"
  fi

  echo "[NanoJSLLM] Installed into ${PREFIX}"
  echo "  Run: ${PREFIX}/bin/nanojsllm-shell        (Desktop App on GUI / Auto-GPU TUI on SSH)"
  echo "  Run: ${PREFIX}/bin/nanojsllm-shell --tui  (Interactive Terminal Engine)"
fi
