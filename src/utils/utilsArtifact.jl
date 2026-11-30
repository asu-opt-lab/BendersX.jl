# Artifact utilities for BendersX benchmark data
# Downloads data from GitHub Releases on first use

using Pkg.Artifacts

const ARTIFACTS_TOML = normpath(joinpath(@__DIR__, "..", "..", "Artifacts.toml"))

"""
    get_artifact_path(name::String, artifacts_toml::String=ARTIFACTS_TOML) -> String

Download artifact if needed and return path to data directory.
"""
function get_artifact_path(name::String, artifacts_toml::String=ARTIFACTS_TOML)
    return ensure_artifact_installed(name, artifacts_toml)
end
