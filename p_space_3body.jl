using LinearAlgebra, SparseArrays, Arpack
include("common.jl")
include("p_space.jl")
include("ho_basis.jl")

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

@time "Block diagonal part" begin
    Hb_blocks = [kron_sum(get_H_matrix((k, kp) -> V_l(j1, k, kp), ks, ws, μ1), get_T_matrix(ks, μ2)) for (j1,_ ) in js]
    Hb = blockdiag(sparse.(Hb_blocks)...)
end

E_max = 30
μω_global = 0.5
μ1ω1 = μω_global * 1/2
μ2ω2 = μω_global * 2

basis_ho = ho_basis_2B(E_max, Λ)

@time "V2_HO" V2_HO =  get_jacobi_V2_matrix(V_of_r, basis_ho, μω_global)

@time "W_right" W_right = get_W_matrix(basis, basis_ho, μ1ω1, μ2ω2; weights=true)
@time "W_left" W_left = get_W_matrix(basis, basis_ho, μ1ω1, μ2ω2; weights=false)

@time "V2" V2 = W_left * V2_HO * transpose(W_right)
@time "H" H = Hb + V2

@time "Eigenvalues" evals, _ = eigs(H, nev=3, ncv=24, which=:SR, maxiter=5000, tol=1e-5, ritzvec=false, check=1)
display(evals)
