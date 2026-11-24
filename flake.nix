{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
    cargo-gpu.url = "path:./nix/cargo-gpu";
    cargo-gpu.inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs =
    {
      self,
      nixpkgs,
      cargo-gpu,
    }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in
    {
      devShells.${system} = {
        default = pkgs.mkShell {
          # rustup rather than a Nix toolchain: rust-gpu's build scripts install and
          # invoke a pinned nightly through rustup. Stable is pinned in rust-toolchain.toml.
          buildInputs = [
            pkgs.just
            pkgs.rustup
            cargo-gpu.packages.${system}.default
          ];

          # winit and wgpu dlopen these at runtime.
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
            pkgs.wayland
            pkgs.libxkbcommon
            pkgs.vulkan-loader
          ];
        };
      };
    };
}
