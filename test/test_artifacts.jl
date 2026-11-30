using Test
using BendersX
using Pkg.Artifacts: artifact_hash, bind_artifact!, create_artifact, with_artifacts_directory

@testset "Benchmark artifacts" begin
    # Check the installed package's registration without contacting its download host.
    @test artifact_hash("uflp_locssall", BendersX.ARTIFACTS_TOML) !== nothing
    @test artifact_hash("cflp_locssall", BendersX.ARTIFACTS_TOML) !== nothing

    mktempdir() do dir
        manifest = joinpath(dir, "Artifacts.toml")
        with_artifacts_directory(joinpath(dir, "artifacts")) do
            # A valid LOCSSALL instance with one facility and ten customers.
            hash = create_artifact() do data_dir
                write(joinpath(data_dir, "fixture"), "1 10\n1 25\n" *
                    join(fill("2", 10), " ") * "\n" *
                    join(fill("3", 10), " ") * "\n")
                write(joinpath(data_dir, "cflp_fixture"), """
                    2 10
                    100 25
                    200 40
                    1 2 3 4 5 6 7 8 9 10
                    11 12 13 14 15 16 17 18 19 20
                    21 22 23 24 25 26 27 28 29 30
                    """)
            end
            bind_artifact!(manifest, "fixture", hash; lazy=true)

            data_dir = BendersX.get_artifact_path("fixture", manifest)
            data = read_uflp_benchmark_data("fixture"; filepath=data_dir)
            @test data.n_facilities == 1
            @test data.n_customers == 10
            @test data.fixed_costs == [25.0]
            @test data.demands == fill(2.0, 10)
            @test data.costs == fill(3.0, 1, 10)

            cflp = read_cflp_benchmark_data("cflp_fixture"; filepath=data_dir)
            @test cflp.n_facilities == 2
            @test cflp.n_customers == 10
            @test cflp.capacities == [100.0, 200.0]
            @test cflp.fixed_costs == [25.0, 40.0]
            @test cflp.demands == collect(1.0:10.0)
            @test cflp.costs == [11 12 13 14 15 16 17 18 19 20;
                                 21 22 23 24 25 26 27 28 29 30]

            @test_throws ErrorException BendersX.get_artifact_path("unregistered", manifest)
        end
    end
end
