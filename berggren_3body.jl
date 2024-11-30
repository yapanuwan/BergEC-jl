using LinearAlgebra, SparseArrays, Arpack
include("helper.jl")
include("p_space.jl")
include("berggren.jl")

println("No of threads = ", Threads.nthreads())

atol = 10^-5
maxevals = 10^5
R_cutoff = 16

Λ = 0
m = 1.0
μ1 = m * 1/2
μ2 = m * 2/3

Va = -2
Ra = 2
V_of_r(r) = Va * exp(-r^2 / Ra^2)
V_l(j, k, kp) = Vl_mat_elem(V_of_r, j, k, kp; atol=atol, maxevals=maxevals, R_cutoff=R_cutoff)

vertices = [0, 0.5 - 0.3im, 1, 4]
subdivisions = [10, 10, 10]
ks, ws = get_mesh(vertices, subdivisions)

jmax = 4
tri((j1, j2)) = triangle_ineq(j1, j2, Λ)
js = collect(Iterators.filter(tri, iter_prod(0:jmax, 0:jmax)))

basis = iter_prod(js, zip(ks, ws), zip(ks, ws)) # basis = ((j1, j2), (k1, w1), (k2, w2))
basis_size = length(js) * length(ks)^2
@assert length(basis) == basis_size "Something wrong with the basis"
println("Basis size = $basis_size")

@time "T" begin
    T_blocks = [kron_sum(get_T_matrix(ks, μ1), get_T_matrix(ks, μ2)) for _ in js]
    T = blockdiag(sparse.(T_blocks)...)
end

@time "V1" begin
    V1_blocks = [kron(get_V_matrix((k, kp) -> V_l(j1, k, kp), ks, ws), I(length(ks))) for (j1, _) in js]
    V1 = blockdiag(sparse.(V1_blocks)...)
end

@time "V_relative" begin
    V_relative_blocks = [kron(get_V_matrix((k, kp) -> V_l(j1, k, kp), ks, ws), get_V_matrix((k, kp) -> V_l(j2, k, kp), ks, ws)) for (j1, j2) in js]
    V_relative = blockdiag(sparse.(V_relative_blocks)...)
end

@time "weights" weights = spdiagm(vcat(fill(kron(ws, ws), length(js))...))

# Moshinsky transform
E_max = 40
μω_global = 0.5
μ1ω1 = μω_global * 1/2
μ2ω2 = μω_global * 2
@time "M" M = get_Moshinsky_in_kspace(E_max, basis, μ1ω1, μ2ω2, Λ)
@time "V2" V2 = M' * weights * V_relative * M * weights

@time "H" H = T + V1 + V2

@time "Eigenvalues" evals, _ = eigs(H, nev=3, ncv=24, which=:SR, maxiter=5000, tol=1e-5, ritzvec=false, check=1)
display(evals)
