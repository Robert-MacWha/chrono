{
  lib,
  rustPlatform,
  fetchFromGitHub,
}:

rustPlatform.buildRustPackage rec {
  pname = "cargo-gpu";
  version = "0.11.0";

  src = fetchFromGitHub {
    owner = "Rust-GPU";
    repo = "rust-gpu";
    rev = "v${version}";
    hash = "sha256-6Dfoh5IiiZgzs7FTR8qZAaDZBwpfbveFQaARDdp63Gw=";
  };

  cargoHash = "sha256-siYe5QLHXROt/1B8734/cVqgpSOqf+1dJfmjU4vhldk=";

  cargoBuildFlags = [
    "-p"
    "cargo-gpu"
  ];

  # Tests install rust-gpu toolchains, which needs network access.
  doCheck = false;

  meta = {
    description = "Installation manager and CLI for rust-gpu shader crates";
    homepage = "https://github.com/Rust-GPU/rust-gpu/tree/main/crates/cargo-gpu";
    license = with lib.licenses; [
      mit
      asl20
    ];
    mainProgram = "cargo-gpu";
  };
}
