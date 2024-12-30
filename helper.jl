using LinearAlgebra, DelimitedFiles

"Sum over array while minimizing catastrophic cancellation as much as possible"
function better_sum(arr::Array{T}) where T<:Real
    pos_arr = arr[arr .> 0]
    neg_arr = arr[arr .< 0]

    sort!(pos_arr)
    sort!(neg_arr, rev=true)

    return sum(pos_arr) + sum(neg_arr)
end

better_sum(arr::Array{ComplexF64}) = better_sum(real.(arr)) + 1im * better_sum(imag.(arr))

"The triangle inequality for angular momenta"
triangle_ineq(l1, l2, L) = abs(l1 - l2) ≤ L && L ≤ (l1 + l2)

"Index of the nearest value in a list to a given reference point"
nearestIndex(list::Array, ref) = argmin(norm.(list .- ref))

"Nearest value in a list to a given reference point"
nearest(list::Array, ref) = list[nearestIndex(list, ref)]

"Simple implementation of the Kronecker sum"
function kron_sum(A::AbstractMatrix, B::AbstractMatrix)
    @assert size(A, 1) == size(A, 2) && size(B, 1) == size(B, 2) "Matrices should be square"
    return kron(A, I(size(B, 1))) + kron(I(size(A, 1)), B)
end

"Flattened vector version of Iterators.product(...) with index hierachy reversed -- leftmost index has the highest hierachy"
iter_prod(args...) = reverse.(collect(Iterators.product(reverse(args)...))[:])

"Export CSV data for a scatter plot taking in data as a list of complex vectors (x=Re, y=Im), and a list of corresponding labels, typically used for EC results"
function exportCSV(file::String, data, labels=nothing)
    columns = ["x" "y" "label"]

    if isnothing(labels)
        columns[end] = ""
        labels = fill("", length(data))
    end
    
    open(file, "w") do f
        writedlm(f, columns)
        for (d, label) in zip(data, labels)
            l = fill(label, length(d))
            writedlm(f, hcat(reim(d)..., l))
        end
    end
end

"c-orthonormalization via Gram-Schmidt"
function gram_schmidt(vecs, ws, precision=1e-10, verbose=false)
    function proj(ui, vi)
        num = sum(vecs[ui] .* ws .* vecs[vi])
        den = sum(vecs[ui] .* ws .* vecs[ui])
        return (num / den) .* vecs[ui]
    end
    mask = ones(Bool, size(vecs)) # vectors to retain
    for i in eachindex(vecs)
        for j in findall(mask[1 : (i - 1)])
            vecs[i] -= proj(j, i)
        end
        norm = sum(vecs[i] .* ws .* vecs[i])
        verbose && println("Mag. of basis vector $i = $(abs(norm))")
        if abs(norm) > precision
            vecs[i] = vecs[i] ./ sqrt(norm)
        else
            mask[i] = false
        end
    end
    return vecs[mask]
end

"Rank of a basis set (pre-normalized) under c-product"
function c_rank(vecs, ws, threshold=1e-8)
    basis = hcat(vecs...)
    N = transpose(basis) * spdiagm(ws) * basis
    abs_singular_values = eigvals(N) .|> abs .|> sqrt
    return count(abs_singular_values .> threshold)
end