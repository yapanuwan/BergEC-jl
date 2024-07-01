include("../berggren_3body_resonance.jl")

@time "Eigenvectors" evals, evecs = eigs(H, sigma=target, maxiter=5000, tol=1e-5, ritzvec=true, check=1)

weights_mat = spdiagm(repeat(kron(ws, ws), jmax + 1))
N = transpose(evecs) * weights_mat * evecs

display(abs.(N))