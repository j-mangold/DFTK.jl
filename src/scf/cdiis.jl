@doc raw"""
First draft of subspace Cdiis implementation in DFTK

┌                  ┐   ┌   ┐   ┌   ┐
│  0   1   1  …  1 │   │ λ │   │ 1 │
│  1  B₁₁ B₁₂ … B₁ₙ│   │c₁ │   │ 0 │
│  1  B₂₁ B₂₂ … B₂ₙ│ · │c₂ │ = │ 0 │
│  ⋮   ⋮   ⋮  ⋱  ⋮ │   │ ⋮ │   │ ⋮ │
│  1  Bₙ₁ Bₙ₂ … Bₙₙ│   │cₙ │   │ 0 │
└                  ┘   └   ┘   └   ┘

"""

@kwdef struct CdiisAcceleration
	errorhistory::Vector{Vector{Matrix{ComplexF64}}}  = []
    hamilhistory::Vector{Vector{Matrix{ComplexF64}}}  = []
    statehistory::Vector{Vector{Matrix{ComplexF64}}}  = []
    B::Vector{Matrix{Float64}}                = [] #stores B_ij = Tr(e_ie_j*) for each kpoint

    depth::Int8           = 10 #maximal depth of Pcdiis accelerator
    switch                = false
    nb::Int8              = 0

    #field to collect stuff for debugging purposes
   history::Dict{String, Vector} = Dict(
        "err"           => Float64[],
        "energy"        => Float64[],
        "comu"          => Matrix{ComplexF64}[],
        "fock"          => Matrix{ComplexF64}[],
        "over1"         => Matrix{ComplexF64}[],
        "over2"         => Matrix{ComplexF64}[],
        "over3"         => Matrix{ComplexF64}[],
        "rho"           => Matrix{ComplexF64}[],
        "psi"           => Matrix{ComplexF64}[],
        "psiold"        => Matrix{ComplexF64}[],
        "sys"           => Matrix{Float64}[],
    )
end

function Base.deleteat!(cdiis::CdiisAcceleration, idx)
   deleteat!(cdiis.errorhistory, idx)
   deleteat!(cdiis.statehistory, idx)
   deleteat!(cdiis.hamilhistory, idx)
   cdiis
end

function Base.popfirst!(cdiis::CdiisAcceleration)
   popfirst!(cdiis.errorhistory)
   popfirst!(cdiis.statehistory)
   popfirst!(cdiis.hamilhistory)
   cdiis
end

function Base.push!(cdiis::CdiisAcceleration, cₙ, ψₙ, hₙ)
    push!(cdiis.errorhistory, cₙ)
    push!(cdiis.statehistory, deepcopy(ψₙ))
    push!(cdiis.hamilhistory, hₙ)

    length(cdiis.errorhistory) > cdiis.depth && popfirst!(cdiis)
    @debug "Pcdiis depth: $(length(cdiis.errorhistory))"
    @assert length(cdiis.errorhistory) <= cdiis.depth
    @assert length(cdiis.errorhistory) == length(cdiis.statehistory)
    @assert length(cdiis.errorhistory) == length(cdiis.hamilhistory)
    cdiis
end

@timing "Pcdiis acceleration" function (cdiis::CdiisAcceleration)(fxₙ, infoₙ,finfoₙ)
	if cdiis.depth <= 1 || isnothing(infoₙ.ψ) || cdiis.nb == 0
        	push!(cdiis.history["err"], 1e3)
        	push!(cdiis.history["energy"],Float64(finfoₙ.energies.total))
		return fxₙ, finfoₙ
	end

	unity = Matrix{ComplexF64}(I,cdiis.nb,cdiis.nb)
	ψ = finfoₙ.ψ
	ψ_old = infoₙ.ψ
	occ_old = infoₙ.occupation
	occ = infoₙ.occupation
	H = finfoₙ.ham

	trafos::Vector = []
	hamils::Vector = []
	errors::Vector = []

    push!(cdiis.history["psi"],    ψ[1])
    push!(cdiis.history["psiold"],    ψ_old[1])
    C = 0
    hamil = 0
    ρ = 0

    push!(cdiis.history["over1"],    ψ_old[1]' * ψ[1])

	for ik in 1:length(ψ)
		k_trafos::Vector = []
		
		#Orthonormalize states:
		overlap = ψ[ik][:,begin:cdiis.nb]' * ψ[ik][:,begin:cdiis.nb]
		A = Symmetric(overlap)^(-0.5)
		ψ[ik][:,begin:cdiis.nb] = ψ[ik][:,begin:cdiis.nb] * A

		#Save Hamiltonian Matrix elements after subspace diagonalization
		hamil  = ψ[ik][:,begin:cdiis.nb]' * (H.blocks[ik] * ψ[ik][:,begin:cdiis.nb])
		λ, U = eigen(Hermitian(hamil))
        hamil = Diagonal(λ)
		push!(hamils, hamil)

		#Compute transformations:
		for it in 1:length(cdiis.statehistory)
			push!(k_trafos, cdiis.statehistory[it][ik][:,begin:cdiis.nb]' * ψ[ik][:,begin:cdiis.nb])
		end
		push!(k_trafos,unity)
		push!(trafos,k_trafos)

		#Compute and save error vector
        ρ = ψ[ik][:,begin:cdiis.nb]' * ψ_old[ik][:,begin:cdiis.nb] * Diagonal(occ_old[ik][begin:cdiis.nb]) * ψ_old[ik][:,begin:cdiis.nb]' * ψ[ik][:,begin:cdiis.nb]
		C = hamil*ρ-ρ*hamil
		if isempty(cdiis.errorhistory)
			push!(cdiis.B, ones(Float64,1,1) .* real(tr(C' * C)))
		end
		push!(errors, C)
	end

	if isempty(cdiis.errorhistory) 
        push!(cdiis, errors, deepcopy(ψ), hamils)
        	push!(cdiis.history["err"], cdiis.B[1][end, end])
        	push!(cdiis.history["energy"],        Float64(finfoₙ.energies.total))
            push!(cdiis.history["comu"],    C)
            push!(cdiis.history["fock"],    hamil)
            push!(cdiis.history["rho"],    ρ)
            push!(cdiis.history["sys"], cdiis.B[1])
		return fxₙ, finfoₙ
	else
		push!(cdiis, errors, ψ, hamils)
	end

	#building new matrices B_ij, only computing the latest column/line and reusing the rest
	lnew = length(cdiis.errorhistory)
	for ik in 1:length(ψ)
		errors_traf::Vector = []

		#transform to current iteration
		for it in 1:length(cdiis.errorhistory)
			push!(errors_traf, trafos[ik][it]' * cdiis.errorhistory[it][ik] * trafos[ik][it])
		end

		b = zeros(Float64,lnew,lnew)
		b_iend = [real(tr(errors_traf[ii]' * errors_traf[end])) 
			  for ii in 1:length(cdiis.errorhistory)]

		b[end,1:end] = b_iend
		b[1:end,end] = b_iend
		b[1:end-1,1:end-1] = cdiis.B[ik][end-lnew+2:end,end-lnew+2:end]
		
		cdiis.B[ik] = b
	end

	if !cdiis.switch
		#for now, only one kpoint
		B = cdiis.B[1]

		#solving for coefficients
		lb = size(B,1)+1
		sys = zeros(Float64,lb,lb)
		sys[2:end,2:end] = B
		sys[2:end,1] .= 1.0
		sys[1,2:end] .= 1.0
		rhs = zeros(lb)
		rhs[1] = 1
		
		coeffs = sys \ rhs
		cs = coeffs[2:end]


		for ik in 1:length(ψ)
			#mixing of pw coefficients of the gauge fixed states ψ_gf
			mixhamil = zeros(ComplexF64, cdiis.nb,cdiis.nb)
			for ii in 1:length(cs)
				hamil_traf = trafos[ik][ii]' * (cdiis.hamilhistory[ii][ik] * trafos[ik][ii])

				axpy!(cs[ii],hamil_traf,mixhamil)
			end

			λ, U = eigen(Hermitian(mixhamil))

			#rotate states accordingly
			result = ψ[ik][:,begin:cdiis.nb] * U
            push!(cdiis.history["over2"],    ψ[1]' * result)
            ψ[ik][:,begin:cdiis.nb] = result

		end
	end

        push!(cdiis.history["over3"],    ψ_old[1]' * ψ[1])
        push!(cdiis.history["err"], cdiis.B[1][end, end])
        push!(cdiis.history["energy"],        Float64(finfoₙ.energies.total))
        push!(cdiis.history["comu"],    C)
        push!(cdiis.history["fock"],    hamil)
        push!(cdiis.history["rho"],    ρ)
        push!(cdiis.history["sys"], cdiis.B[1])

	#density needs to be updated after mixing states

	if cdiis.switch
		return fxₙ, finfoₙ
	else
        return compute_density(H.basis, ψ, occ), finfoₙ
	end
end
