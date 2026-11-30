using Test
using BendersX
using JuMP

@testset "Copying linking variables between JuMP models" begin
    source = Model()
    @variable(source, scalar, Bin)
    @variable(source, vector[1:2] >= 0)
    @variable(source, matrix[1:3, 1:4])
    @variable(source, offset[2:3])
    @variable(source, named[[:A, :B]])
    @variable(source, mixed[1:2, 2:3, [:A, :B], 4:5])
    @variable(source, triangular[i=1:2, j=i:2, k=j:4])
    @variable(source, filtered[i=1:4; iseven(i)])

    destination = Model()
    linking = (; scalar, vector, matrix, offset, named, mixed, triangular, filtered)
    copied = BendersX.copy_variables!(destination, linking)
    @test keys(copied) == keys(linking)

    @testset "Scalar" begin
        @test copied.scalar === destination[:scalar]
        @test owner_model(copied.scalar) === destination
        @test !is_binary(copied.scalar)

        constraint = @constraint(destination, copied.scalar == 1)
        @test normalized_coefficient(constraint, copied.scalar) == 1
    end

    for key in (:vector, :matrix, :offset, :named, :mixed, :triangular, :filtered)
        @testset "$key" begin
            original = linking[key]
            target = copied[key]
            @test target === destination[key]
            @test typeof(target) === typeof(original)
            @test Set(eachindex(target)) == Set(eachindex(original))

            constraint = @constraint(destination, sum(target) == 1)
            for index in eachindex(original)
                @test owner_model(target[index]) === destination
                @test normalized_coefficient(constraint, target[index]) == 1
            end
        end
    end

    @test axes(copied.offset) == (2:3,)
    @test axes(copied.named) == ([:A, :B],)
    @test axes(copied.mixed) == axes(mixed)
    @test owner_model(copied.mixed[2, 3, :A, 4]) === destination
    @test owner_model(copied.triangular[1, 2, 3]) === destination
    @test owner_model(copied.filtered[2]) === destination
    @test !has_lower_bound(copied.vector[1])
    @test num_variables(destination) == 1 + sum(length(linking[key]) for key in keys(linking) if key != :scalar)
end
