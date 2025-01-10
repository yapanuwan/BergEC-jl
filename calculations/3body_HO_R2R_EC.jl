include("../EC.jl")

ref_E = 5.9673 - 0.0006im

training_c = 2.0 : -0.2 : 1.2
extrapolating_c = 1.05 .- [0.0 : 0.1 : 0.4; 0.45 : 0.05 : 0.60]

include("../ho_basis_3body_resonance.jl")
@time "H0" H0 = T1 + T2 + T_cross

EC = affine_EC(H0, V)
train!(EC, training_c; ref_eval=ref_E, CAEC=false)
extrapolate!(EC, extrapolating_c)

exportCSV(EC, "temp/HO_R2R.csv")
plot(EC, "temp/HO_R2R.pdf")
