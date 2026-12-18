{
  description = "openvino-server: OpenAI-compatible image/text generation server for OpenVINO GenAI on Drogon";

  inputs = {
    nixpkgs.url = "https://channels.nixos.org/nixos-unstable/nixexprs.tar.xz";
  };

  outputs =
    {
      self,
      nixpkgs,
    }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config = {
          allowUnfree = true;
        };
      };

      # xgrammar is fetched by openvino-genai's CMake with FetchContent. Feed it
      # a prepared source tree so the sandbox never needs GitHub access.
      xgrammar-src-raw = pkgs.fetchFromGitHub {
        owner = "mlc-ai";
        repo = "xgrammar";
        rev = "v0.1.31";
        hash = "sha256-YFuH1HytDSiBRLs2cEkO2brGm8DgwcTeTRsBKf6lmrY=";
      };

      # xgrammar bundles dlpack as a git submodule, absent from the tarball.
      dlpack-src = pkgs.fetchFromGitHub {
        owner = "dmlc";
        repo = "dlpack";
        rev = "v0.7";
        hash = "sha256-wDPWTEeEfcqtGHv5Q6oANYGu1ZhYDqNHPt9K4zQ0Jgo=";
      };

      xgrammar-src = pkgs.runCommand "xgrammar-src-0.1.31" { } ''
        mkdir -p $out
        cp -r ${xgrammar-src-raw}/. $out/
        chmod -R u+w $out
        mkdir -p $out/3rdparty/dlpack
        cp -r ${dlpack-src}/. $out/3rdparty/dlpack/
        substituteInPlace $out/cmake/config.cmake \
          --replace-fail \
            'set(XGRAMMAR_BUILD_PYTHON_BINDINGS ON)' \
            'set(XGRAMMAR_BUILD_PYTHON_BINDINGS OFF)'
        # xgrammar forces -flto=auto on GCC, producing an LTO archive that the
        # non-LTO openvino_genai .so link cannot consume.
        substituteInPlace $out/CMakeLists.txt \
          --replace-fail \
            '-Wno-error=free-nonheap-object -flto=auto' \
            '-Wno-error=free-nonheap-object -Wno-error=array-bounds'
      '';

      # Use the upstream nixpkgs OpenVINO from the binary cache. Wrap only the
      # lib output to add the Intel NPU compiler libraries, so OpenVINO itself
      # is not rebuilt.
      openvino-base = pkgs.openvino;
      openvino = pkgs.runCommand "openvino-npu-${openvino-base.version}" {
        passthru = openvino-base.passthru // {
          inherit (openvino-base) dev out python;
          lib = openvino-npu-lib;
        };
        inherit (openvino-base) version;
      } ''
        mkdir -p $out
        for f in ${openvino-base}/*; do
          name=$(basename "$f")
          if [ ! -e "$out/$name" ]; then
            ln -s "$f" "$out/$name"
          fi
        done
        ln -s ${openvino-base.dev} $out/dev
        ln -s ${openvino-npu-lib}/lib $out/lib
      '';
      openvino-npu-lib = pkgs.runCommand "openvino-npu-lib-${openvino-base.version}" {
        passthru = openvino-base.lib.passthru // { };
        inherit (openvino-base.lib) version;
      } ''
        mkdir -p $out/lib
        for f in ${openvino-base.lib}/lib/*; do ln -s "$f" $out/lib/$(basename "$f"); done
        rm -f $out/lib/openvino
        mkdir -p $out/lib/openvino
        for f in ${openvino-base.lib}/lib/openvino/*; do
          ln -s "$f" $out/lib/openvino/$(basename "$f")
        done
        for f in \
          libopenvino_intel_npu_compiler_loader.so \
          libopenvino_intel_npu_compiler.so \
          libopenvino_intel_npu_vm_runtime.so; do
          ln -s ${pkgs.openvino-intel-npu-compiler}/lib/$f $out/lib/openvino/$f
        done
      '';

      openvino-genai = (pkgs.openvino-genai.override { inherit openvino openvino-tokenizers; }).overrideAttrs (old: {
        # The source is read-only in the Nix store, so disable genai's attempt
        # to rewrite xgrammar's config.cmake in place.
        postPatch = (old.postPatch or "") + ''
          substituteInPlace src/cpp/CMakeLists.txt \
            --replace-fail \
              '            file(WRITE "''${CONFIG_FILE}" "''${MODIFIED_CONFIG}")' \
              '            # file(WRITE "''${CONFIG_FILE}" "''${MODIFIED_CONFIG}")'
        '';
        cmakeFlags = (pkgs.lib.remove (pkgs.lib.cmakeBool "ENABLE_XGRAMMAR" false) old.cmakeFlags)
          ++ [
            (pkgs.lib.cmakeBool "ENABLE_XGRAMMAR" true)
            (pkgs.lib.cmakeBool "ENABLE_TESTS" false)
            (pkgs.lib.cmakeFeature "FETCHCONTENT_SOURCE_DIR_XGRAMMAR" "${xgrammar-src}")
          ];
        doCheck = false;
      });

      openvino-tokenizers = pkgs.openvino-tokenizers;
    in
    {
      packages.${system} = {
        default = pkgs.callPackage ./nix/server.nix {
          inherit openvino openvino-genai openvino-tokenizers;
        };
        inherit openvino openvino-genai openvino-tokenizers;
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [
          pkgs.cmake
          pkgs.ninja
          pkgs.pkg-config
          pkgs.openssl
          pkgs.nlohmann_json
          pkgs.ffmpeg
          openvino-tokenizers
          openvino
          openvino-genai
          pkgs.drogon
        ];

        shellHook = ''
          export OpenVINOGenAI_DIR="${openvino-genai.dev}/lib/cmake"
          export nlohmann_json_DIR="${pkgs.nlohmann_json}/lib/cmake/nlohmann_json"
          export Drogon_DIR="${pkgs.drogon}/lib/cmake/Drogon"
          export OpenVINO_DIR="${openvino.dev}/lib/cmake"
          export CMAKE_PREFIX_PATH="${openvino-genai.dev}:${pkgs.nlohmann_json}:${pkgs.drogon}:${openvino}"
          # genai dlopens libopenvino_tokenizers.so (see tokenizer/tokenizers_path.cpp).
          export OPENVINO_TOKENIZERS_PATH_GENAI="${openvino-tokenizers}/lib/libopenvino_tokenizers.so"
          export LD_LIBRARY_PATH="${openvino-genai}/lib:${openvino.lib}/lib:${openvino.lib}/lib/openvino:${pkgs.drogon}/lib:''${LD_LIBRARY_PATH:-}"
          echo "openvino-server dev shell ready."
          echo "  cmake -S . -B build -GNinja -DCMAKE_BUILD_TYPE=Release"
          echo "  cmake --build build"
          echo "  ./build/openvino-server --txt2img /path/to/qwen-image"
        '';
      };
    };
}
