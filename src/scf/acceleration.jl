@doc raw"""
General Accelerator framework to work with Anderson & PCDIIS

The history management is shared, while the function accelerate() dispatches
to the different kinds of acceleration.
"""

#struct to hold the memory of the Accelerator 
#It also includes the variables needed to determine which iterates to keep 
#and which to drop

@kwdef struct AccelerationMemory
    iterates::Vector        = []
    residuals::Vector       = []
    errors::Vector          = []
    depth::Int              
    errorfactor::Float64    
    maxcond::Float64        
end

Base.length(mem::AccelerationMemory)  = length(mem.iterates)
Base.isempty(mem::AccelerationMemory) = isempty(mem.iterates)

function Base.deleteat!(mem::AccelerationMemory, idx) 
    deleteat!(mem.iterates,  idx)
    deleteat!(mem.residuals, idx)
    deleteat!(mem.errors,    idx)
    mem
end

function Base.popfirst!(mem::AccelerationMemory) 
    popfirst!(mem.iterates)
    popfirst!(mem.residuals)
    popfirst!(mem.errors)
    mem
end

function Base.push!(mem::AccelerationMemory, xₙ, rₙ, eₙ) 
    push!(mem.iterates, xₙ)
    push!(mem.residuals, rₙ)
    push!(mem.errors, eₙ)
    length(mem) > mem.depth && popfirst!(mem)
    @debug "Accelerator depth: $(length(mem.iterates))"
    @assert length(mem) <= mem.depth
    @assert length(mem) == length(mem.residuals) == length(mem.errors)
    mem
end

function adapt_memory(mem::AccelerationMemory)
    min_error = minimum(mem.errors)
    dropindices = findall(mem.errors[1:end-1] .> mem.errorfactor * min_error)
    if !isempty(dropindices)
        @debug "Accelerator adaptive depth: Deleting $dropindices"
        deleteat!(mem, dropindices)
    end
end

function solve_for_βs(M, rhs, mem::AccelerationMemory; droplines=true)
    # Ensure the condition number of M stays below maxcond, else prune the history
    Mfac = qr(M)
    while size(M, 2) > 1 && cond(Mfac.R) > mem.maxcond
        # Drop the entry with largest error, but keep the (n-1)-st entry in any case.
        error_max, idrop = findmax(mem.errors[1:end-1])
        @debug "Accelerator cond(M) = $(cond(Mfac.R)): Dropping $idrop, error=$error_max"
        deleteat!(mem, idrop)
        kept_cols = collect(1:size(M, 2))
        deleteat!(kept_cols, idrop)
        #This is ugly, implements different pruning for Anderson and Pcdiis.
        #Default is Pcdiis behaviour
        if droplines
            M = @view M[kept_cols, kept_cols]
            rhs = @view rhs[kept_cols]
        else
            M = @view M[:, kept_cols]
        end
        Mfac = qr(M)
    end
    - (Mfac \ rhs)
end

#Types for dispatch logic
abstract type AccelerationType end
struct PcdiisType   <: AccelerationType end
struct AndersonType <: AccelerationType end
struct EdiisType    <: AccelerationType end
struct CdiisType    <: AccelerationType end

struct Acceleration{T<:AccelerationType}
    type::T
    memory::AccelerationMemory
    specifics::Dict{Symbol,Any} 
end

function Acceleration(a_type::AccelerationType; depth::Integer=10, errorfactor::Real=1e5, maxcond::Real=1e6, kwargs...)
    memory = AccelerationMemory(; depth, errorfactor, maxcond)
    specifics = init_specifics(a_type; kwargs...)
    Acceleration(a_type, memory, specifics)
end

@timing "Acceleration" function (acc::Acceleration)(xₙ, fxₙ, info)
    accelerate(acc, xₙ, fxₙ, info)
end

#####Dispatch to PCDIIS##############
 
@doc raw"""
Rudimentary PCDIIS implementation

PCDIIS stands for Projected-Commutator-DIIS and is an attempt to make CDIIS feasible for large basis sets.
Instead of computing e = [H,ρ] in the full basis, this is only done in a subspace: ē = <ψ_ref|e|ψ_ref>
Instead of mixing full density or Fock matrices, 
the occupied states are mixed after gauge fixing (gf): ψ_gf = |ψ_occ><ψ_occ|ψ_ref_occ>

[^HLY17]: Hu, Lin, Yang. Journal of chemical theory and computation **13.11**, 5458-5467 (2017) DOI [10.1021/acs.jctc.7b00892](https://doi.org/10.1021/acs.jctc.7b00892) 
"""
 
init_specifics(::PcdiisType; reference=nothing, kwargs...) = 
    Dict{Symbol,Any}(:reference => reference)

function accelerate(acc::Acceleration{PcdiisType}, xₙ, fxₙ, info)
    if acc.memory.depth == 0 || acc.memory.errorfactor ≤ 1 || acc.memory.maxcond ≤ 1 || isnothing(xₙ.ψ) || isnothing(xₙ.occupation)
        return fxₙ
    end

    ψ_ref = acc.specifics[:reference]

    mask = xₙ.occupation[1] .> 0
	old_length = length(mask)
	mask_ref = deepcopy(mask)
	resize!(mask_ref, size(ψ_ref[1],2))
	mask_ref[old_length+1:end] .= false

    #compute iterates and residuals from input
	k_errors::Vector = []
	k_states::Vector = []

	for ik in 1:length(fxₙ.ψ)
        #compute gauge-fixed states (iterate)
		push!(k_states, fxₙ.ψ[ik][:,mask] * (fxₙ.ψ[ik][:,mask]' * ψ_ref[ik][:,mask_ref]))

        #Compute and save commutator (residual)
		ψ_ref_H_ψ_old = ψ_ref[ik]' * (info.ham.blocks[ik] * xₙ.ψ[ik][:,mask])
		ψ_old_ψ_ref   = xₙ.ψ[ik][:,mask]' * ψ_ref[ik]
		C = ψ_ref_H_ψ_old * ψ_old_ψ_ref - ψ_old_ψ_ref' * ψ_ref_H_ψ_old'
		push!(k_errors, C)
	end

    #Fill history and delete iterates with error > min(errors) * errorfactor
    push!(acc.memory, k_states, k_errors, sum([norm(C)^2 for C in k_errors]))
    if length(acc.memory) < 2
        return fxₙ
    end

    adapt_memory(acc.memory)

    #build matrix Mij & vector bj
    Rs = acc.memory.residuals
    if length(Rs) < 2
        return fxₙ
    end

    M = Vector{Any}()
    b = Vector{Any}()
    Y = [Rs[i-1] .- Rs[i] for i in 2:length(Rs)] 
    n = length(Y)
	for ik in 1:length(fxₙ.ψ)
        push!(b, vec([real(dot(Y[i][ik], Rs[end][ik])) for i in 1:n]))
        m = zeros(Float64, n, n)
        for i in 1:n, j in i:n
            m[i,j] = m[j,i] =  real(dot(Y[i][ik], Y[j][ik]))
        end
        push!(M, m)
	end

    #for now only one kpoint, later need to implement proper k-weights
    βs = solve_for_βs(M[1], b[1], acc.memory)

    Φs = acc.memory.iterates
    ΔΦ = [Φs[i-1] .- Φs[i] for i in 2:length(Φs)] 
	for ik in 1:length(fxₙ.ψ)
		#mixing of pw coefficients of the gauge fixed states ψ_gf
        Φmix = copy(Φs[end][ik])
		for iβ in 1:length(βs)
            axpy!(βs[iβ], ΔΦ[iβ][ik], Φmix)
		end

		fxₙ.ψ[ik][:,mask] = Φmix
		fxₙ.ψ[ik] = Matrix(qr(fxₙ.ψ[ik]).Q)
	end

    fxₙ
end

##### Dispatch to subspace EDIIS ########
 
init_specifics(::EdiisType; kwargs...) = 
    Dict{Symbol,Any}()

function accelerate(acc::Acceleration{EdiisType}, xₙ, fxₙ, info)
    if acc.memory.depth == 0 || acc.memory.errorfactor ≤ 1 || acc.memory.maxcond ≤ 1 || isnothing(xₙ.F) || isnothing(xₙ.D)
        return fxₙ
    end
    mem = acc.memory

    energy = info.history_Etot[end]
    error = norm(fxₙ.F * fxₙ.D - fxₙ.D * fxₙ.F)

    # Memory layout:
    #   mem.iterates[i]  – SCF state carrying (Dᵢ, Fᵢ)
    #   mem.residuals[i] – total energy Eᵢ  (repurposed storage slot)
    #   mem.errors[i]    – commutator norm ‖[Fᵢ, Dᵢ]‖ (drives adapt_memory)
    push!(mem, fxₙ, energy, error)

    # A single stored point gives no mixture to optimise
    length(mem) < 2 && return fxₙ

    # Drop iterates whose commutator error greatly exceeds the current best
    adapt_memory(mem)
    n = length(mem)

    # Heavy pruning can leave a single entry; nothing to mix in that case
    n < 2 && return mem.iterates[end]

    # ── Build the EDIIS B-matrix ──────────────────────────────────────────────
    # B[i,j] = Tr[(Fᵢ − Fⱼ)(Dᵢ − Dⱼ)]; symmetric, zero diagonal.
    # real(dot(ΔF, ΔD)) computes this as a Frobenius inner product in O(Nᵦ²)
    # rather than forming the full matrix product in O(Nᵦ³).
    T = real(eltype(fxₙ.D))
    B = zeros(T, n, n)
    for i in 1:n, j in (i + 1):n
        ΔF      = mem.iterates[i].F - mem.iterates[j].F
        ΔD      = mem.iterates[i].D - mem.iterates[j].D
        B[i, j] = real(dot(ΔF, ΔD))   # = Tr[(Fᵢ−Fⱼ)(Dᵢ−Dⱼ)] for sym./Hermitian F, D
        B[j, i] = B[i, j]
    end

    # Stored energies form the linear term in f(c)
    E_vec = Float64[mem.residuals[i] for i in 1:n]

    # ── Solve the EDIIS QP and form the interpolated state ────────────────────
    c     = ediis_solve_qp(E_vec, B)

    # ── Stagnation check ──────────────────────────────────────────────────────
    # If the newest iterate receives zero weight the interpolated Fock F̃ is
    # identical to the previous step's F̃ and the SCF is trapped in a cycle.
    # Replace c with a non-optimal but progressing solution.
    if c[end] < 1e-10
        @debug "EDIIS: newest iterate has zero weight — applying stagnation fallback"
        c = ediis_fallback_coefficients(E_vec, B)
    end

    D_mix = sum(c[i] * mem.iterates[i].D for i in 1:n)
    F_mix = sum(c[i] * mem.iterates[i].F for i in 1:n)

    # Return state with interpolated (D̃, F̃).
    # Works as-is for a NamedTuple state (; D=…, F=…).
    # ↓ For a custom struct use e.g. typeof(fxₙ)(D_new, F_new) instead.
    return (; D = D_mix, F = F_mix)
end
# ─────────────────────────────────────────────────────────────────────────────

"""
    ediis_solve_qp(E, B) -> c

Solve the EDIIS quadratic programme

    min  E·c − ½cᵀBc    s.t.  c ≥ 0,  Σcᵢ = 1

by exhaustive enumeration of all 2ⁿ−1 non-empty free sets S ⊆ {1,…,n}.
For each S the equality-constrained KKT system

    ⎡ Bₛ  1 ⎤  ⎡ c ⎤   ⎡ Eₛ ⎤
    ⎣ 1ᵀ  0 ⎦  ⎣ λ ⎦ = ⎣  1 ⎦

is solved; only admissible solutions (all cᵢ ≥ 0) are kept.
The admissible solution with the lowest objective is returned.  Exact for n ≲ 15.

Reference: Kudin, Scuseria & Cancès, J. Chem. Phys. 116, 8255 (2002), eq. (16).
"""
function ediis_solve_qp(E::AbstractVector, B::AbstractMatrix)
    n = length(E)
    n == 1 && return [1.0]

    best_c   = fill(1.0 / n, n)                               # uniform fallback
    best_val = dot(E, best_c) - 0.5 * dot(best_c, B * best_c)

    for mask in 1:(1 << n) - 1
        free = [i for i in 1:n if (mask >> (i - 1)) & 1 == 1]
        m    = length(free)

        M   = [B[free, free]  ones(m, 1)
               ones(1, m)     0.0       ]
        rhs = [E[free]; 1.0]

        sol    = try M \ rhs catch; continue end
        c_free = sol[1:m]

        all(≥(-1e-10), c_free) || continue

        c       = zeros(n)
        c[free] = max.(c_free, 0.0)
        c     ./= sum(c)

        val = dot(E, c) - 0.5 * dot(c, B * c)
        if val < best_val
            best_val = val
            best_c   = copy(c)
        end
    end

    return best_c
end


# ─────────────────────────────────────────────────────────────────────────────

"""
    ediis_fallback_coefficients(E, B) -> c

Fallback used when ediis_solve_qp assigns zero weight to the newest iterate
(index n), which would trap the SCF in a cycle.

Starting from c = eₙ (all weight on the newest iterate), older iterates are
blended in one at a time via a 1D line search, working backwards i = n−1,…,1:

    d   = eᵢ − c                       (direction toward iterate i)
    α*  = argmin f(c + α·d),  α ∈ [0,1]
    c   ← c + α*·d

The 1D objective  g(α) = f(c + αd)  is quadratic in α:

    g(α) = const + α·A − ½α²·C
    A = E·d − cᵀBd,    C = dᵀBd

For HF, C ≤ 0 (g is convex), so α* = A/C clamped to [0,1].
For C ≥ 0 (flat/concave) the minimum is at the better endpoint.

Because we always start from eₙ, the newest iterate retains nonzero weight
throughout (each step scales c[n] by (1−α) ≥ 0), guaranteeing SCF progress.

Reference: Kudin, Scuseria & Cancès, J. Chem. Phys. 116, 8255 (2002),
           paragraph following eq. (16).
"""
function ediis_fallback_coefficients(E::AbstractVector, B::AbstractMatrix)
    n = length(E)

    # All weight on the newest iterate — it is guaranteed to appear in the output
    c = zeros(n)
    c[n] = 1.0

    # Blend in each older iterate via a 1D line search, most recent first
    for i in (n - 1):-1:1
        d    = -copy(c)
        d[i] += 1.0              # d = eᵢ − c

        A = dot(E, d) - dot(c, B * d)    # slope of g at α = 0
        C = dot(d, B * d)                # −(curvature of g)

        α = if C < -1e-14
                # g is convex along d (typical for HF): analytic interior minimum
                clamp(A / C, 0.0, 1.0)
            else
                # g is flat or concave along d: minimum is at one of the endpoints
                val_0 = dot(E, c)     - 0.5 * dot(c,     B * c)
                c1    = c + d          # = eᵢ
                val_1 = dot(E, c1)    - 0.5 * dot(c1,    B * c1)
                val_1 < val_0 ? 1.0 : 0.0
            end

        c = c + α * d
    end

    return c
end

##### Dispatch to CDIIS #################

init_specifics(::CdiisType; kwargs...) = 
    Dict{Symbol,Any}()

function accelerate(acc::Acceleration{CdiisType}, xₙ, fxₙ, info)
    if acc.memory.depth == 0 || acc.memory.errorfactor ≤ 1 || acc.memory.maxcond ≤ 1 || isnothing(xₙ.F) || isnothing(xₙ.D)
        return fxₙ
    end
    mem = acc.memory

    commutator = fxₙ.F * fxₙ.D .- fxₙ.D * fxₙ.F
    error    = norm(commutator)
    println(error)

    push!(mem, fxₙ, commutator, error)

    length(mem) < 2 && return fxₙ

    adapt_memory(mem)
    n = length(mem)

    n < 2 && return mem.iterates[end]
    
    iters = mem.iterates
    rs    = mem.residuals
   
    B = zeros(Float64, n, n)
    for i in 1:n, j in i:n
        B[i,j] = real(tr(rs[i]' * rs[j]))
        B[j,i] = B[i,j]
    end
    M = zeros(Float64, n+1, n+1)
    rhs = zeros(Float64, n+1)
    M[2:end,2:end] = B
    M[2:end, 1]   .= 1.0
    M[1, 2:end]   .= 1.0
    rhs[1] = 1
    coeffs = M\rhs
    c = coeffs[2:end]

    Dmix = sum(c[i] .* iters[i].D for i in 1:n)
    Fmix = sum(c[i] .* iters[i].F for i in 1:n)


    return (; D = Hermitian(Dmix), F = Hermitian(Fmix))
end



##### Dispatch to Anderson ##############
 

@doc raw"""
Quick and dirty Anderson implementation. Not particularly optimised.

Accelerates the iterative solution of ``f(x) = 0`` according to a
damped preconditioned scheme
```math
   xₙ₊₁ = xₙ + αₙ P⁻¹ f(xₙ)
```
Where ``f(x)`` computes the residual (e.g. `SCF(x) - x`)
Further define
   - preconditioned residual  ``Pf(x) = P⁻¹ f(x)``
   - fixed-point map          ``g(x)  = x + α Pf(x)``
where the ``α`` may vary between steps.

Finds the linear combination ``xₙ₊₁ = g(xₙ) + ∑ᵢ βᵢ (g(xᵢ) - g(xₙ))``
such that ``|Pf(xₙ) + ∑ᵢ βᵢ (Pf(xᵢ) - Pf(xₙ))|²`` is minimal.

While doing this `AndersonAcceleration` ensures that the history size (number of ``g(xᵢ)``
considered) never exceeds `m`. This value should ideally be chosen to be the maximal
value fitting in memory as we use other measures on top to take care of conditioning issues,
namely:
- We follow [^CDLS21] (adaptive Anderson acceleration) and drop iterates, which do not satisfy
  ```math
      \|P⁻¹ f(xᵢ)\| < \text{errorfactor} minᵢ \|P⁻¹ f(xᵢ)\|.
  ```
  This means the best way to save memory is to reduce `errorfactor` to `1e3` or `100`,
  which reduces the effective window size.
  Note that in comparison to the adaptive depth reference implementation of [^CDLS21], we
  use ``\text{errorfactor} = 1/δ``.
- Additionally we monitor the conditioning of the Anderson linear system and if it exceeds
  `maxcond` we drop the entries with largest residual norm ``\|P⁻¹ f(xᵢ)\|``
  (but never the most recent, i.e. ``n-1``-st, iterate).

[^CDLS21]: Chupin, Dupuy, Legendre, Séré. Math. Model. Num. Anal. **55**, 2785 (2021) dDOI [10.1051/m2an/2021069](https://doi.org/10.1051/m2an/2021069)
"""

init_specifics(::AndersonType; α::Real=1.0, kwargs...) =
    Dict{Symbol,Any}(:α => α)

function accelerate(acc::Acceleration{AndersonType}, xₙ::AbstractArray, fxₙ::AbstractArray, info)
    α = acc.specifics[:α]
    if acc.memory.depth == 0 || acc.memory.errorfactor ≤ 1 || acc.memory.maxcond ≤ 1
        return xₙ + α * (fxₙ - xₙ) # Disables Anderson
    elseif length(acc.memory) < 1
        Pfxₙ = fxₙ-xₙ
        push!(acc.memory, vec(xₙ), vec(Pfxₙ), norm(Pfxₙ))
        return  xₙ + α * (fxₙ - xₙ)
    end
    
    Pfxₙ = vec(fxₙ-xₙ)
    xₙ = vec(xₙ)

    # Adaptive depth Anderson: Ensure |Pfxᵢ| ≤ errorfactor * minᵢ |Pfxᵢ|, but keep
    # (n-1)-st entry in any case.
    adapt_memory(acc.memory)

    Pfxs = acc.memory.residuals
    xs = acc.memory.iterates
    
    M = stack(Pfxs) .- Pfxₙ  # Mᵢⱼ = (Pfxⱼ)ᵢ - (Pfxₙ)ᵢ
    # We need to solve 0 = M' Pfxₙ + M'M βs <=> βs = - (M'M)⁻¹ M' Pfxₙ
     
    # TODO If memory pressure is high, automatically drop old iterates here
    #      (Note: This quickly happens in GPU scenarios)
    βs = solve_for_βs(M, Pfxₙ, acc.memory, droplines=false)
    βs = to_cpu(βs)  # GPU computation only : get βs back on the CPU so we can iterate through it

    xₙ₊₁ = xₙ .+ α .* Pfxₙ
    
    for (iβ, β) in enumerate(βs)
        xₙ₊₁ .+= β .* (xs[iβ] .- xₙ .+ α .* (Pfxs[iβ] .- Pfxₙ))
    end

    push!(acc.memory, xₙ, Pfxₙ, norm(Pfxₙ))
    fxₙ = reshape(xₙ₊₁, size(fxₙ))
    return fxₙ
end
