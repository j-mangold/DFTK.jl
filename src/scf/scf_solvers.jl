# these provide fixed-point solvers that can be passed to `self_consistent_field`

# the fp_solver function must accept being called like
# `fp_solver(f, x0, info0; maxiter)`, where `f` is the fixed-point map.
#
# The fixed-point map `f` is expected to be called as such:
#    `(fx, info) = f(x, info)`
# The`info` contains auxiliary state, including two boolean flags:
#    `info.converged`: flagged inside `f` if the convergence criterion is achieved.
#    `info.timedout`: flagged inside `f` if a timeout is achieved.
# The fixed-point function `f` is just passive in the sense that it flags these,
# but still can be called further. The decision-making is left to the solver,
# with the default convention being that either of these flags leads to termination.
#
# The solver must return an object supporting res.fixpoint and res.info

"""
Create a simple fixed-point iterations-based solver, updating the density
as -`x = damping * x_new + (1 - damping) * x`. For applying damping or mixing,
see also the other keyword arguments of [`self_consistent_field`](@ref).
"""
function scf_damping_solver(; damping=1.0)
    function fp_solver(f, x0::DensityType, info0; maxiter)
        β = damping
        x = x0
        info = info0
        for i = 1:maxiter
            fx, info = f(x, info)
            if info.converged || info.timedout
                break
            end
            x = β * fx + (1 - β) * x
        end
        (; fixpoint=x, info)
    end
end

@doc raw"""
General solver function to use with acceleration schemes that take into account
multiple iterations. This solver accepts any the StateType,
but AndersonType requires DensityType and PcdiisType requires OrbitalType

## Keyword arguments for any acceleration scheme, affecting history control:
- `depth::Integer`  (default: `10`) Maximal Accelerator history size
- `m_start::Integer`(default: `1`)  Start collecting history in the `m_start`th SCF iteration
- `maxcond::Real`   (default: `1e6`)
  Maximal condition number of M_ij; a larger value triggers truncation of the
  older entries in the history.
- `errorfactor::Real` (default: `1e5`): We follow [^CDLS21] (adaptive Anderson/CDIIS acceleration)
  and drop iterates, which do not satisfy
  ```math
      \|rᵢ\| < \text{errorfactor} minᵢ \|rᵢ\|
  ```
  where r denotes the error vector.
  This means the best way to save memory is to reduce `errorfactor` to `1e3` or `100`,
  which reduces the effective history size.

## Keyword arguments specific to Anderson acceleration:
- `α::Real` (default: `1.0`) damping factor, in addition to Anderson acceleration

## Keyword arguments specific to PCDIIS acceleration:
- `ψ_ref::Vector{Matrix{ComplexF64}}` (default: `nothing`) Reference wave funcitons for PCDIIS

"""

#TODO: Test defaults for errorfactor & maxcond for PCDIIS
#TODO: Implementing an approtiate nbandsalg for PCDIIS. 
function scf_accelerated_solver(; a_type::AccelerationType=AndersonType(), m_start::Integer=1, kwargs...)
    function accelerated_solver(f, x0::StateType, info0; maxiter)
        x = x0
        info = info0
        acceleration = Acceleration(a_type; kwargs...)
        for i = 1:maxiter
            fx, info = f(x, info)
            if info.converged || info.timedout
                break
            end
            if i < m_start
                @debug "Skipping acceleration in iteration $i"
                x = fx
            else
                @debug "Using acceleration in iteration $i"
                x = acceleration(x, fx, info)
            end
        end
        (; fixpoint=x, info)
    end
end

#################### BELOW OLD SOLVER FUNCTIONS STILL KEPT FOR TESTING ####################

@doc raw"""
Create a Pcdiis-accelerated SCF solver for the [`self_consistent_field`](@ref) solver.
This also changes info.ψ!

## Keyword arguments for any acceleration scheme affecting history control
- `depth::Integer`  (default: `10`) Maximal Accelerator history size
- `m_start::Integer`(default: `1`)  Start collecting history in the `m_start`th SCF iteration

[^HLY17]: Hu, Lin, Yang. Journal of chemical theory and computation **13.11**, 5458-5467 (2017) DOI [10.1021/acs.jctc.7b00892](https://doi.org/10.1021/acs.jctc.7b00892) 
"""

#to be replaced by the accelerated solver above
function scf_pcdiis_solver(; m_start::Integer=1, ψ_ref=Vector{Matrix{ComplexF64}}(), ψ_res=Vector{Matrix{ComplexF64}}(), on_history = nothing, fock=nothing, nb=0, basis_in=nothing, kwargs...)
    function pcdiis(f, x0, info0; maxiter)
        x = x0
        info = info0

	    acceleration = PcdiisAcceleration(; ψ_ref=ψ_ref, ψ_res=ψ_res, nb=nb, kwargs...)
        for i = 1:maxiter
            fx, finfo = f(x, info)

            if finfo.converged || finfo.timedout
		        info = finfo
                break
            end

            if i < m_start
                @debug "Skipping Pcdiis acceleration in iteration $i"
                x = fx
		        info = finfo
            else 
                @debug "Using Pcdiis acceleration in iteration $i"
		        x, info = acceleration(fx, info, finfo)
            end
        end
	    isnothing(on_history) || on_history(acceleration.history)
        isnothing(fock) || append!(fock, acceleration.fock)
        (; fixpoint=x, info)
    end
end

@doc raw"""
Create an anderson-accelerated SCF solver for the [`self_consistent_field`](@ref) solver.

## Keyword arguments
- `m::Integer`       (default: `10`) Maximal Anderson history size
- `m_start::Integer` (default: `1`)  Start collecting history in the `m_start`th SCF iteration
- `maxcond::Real` (default: `1e6`)
  Maximal condition number in Anderson matrix; a larger value triggers truncation of the
  older entries in the Anderson history.
- `errorfactor::Real` (default: `1e5`): We follow [^CDLS21] (adaptive Anderson acceleration)
  and drop iterates, which do not satisfy
  ```math
      \|r(ρᵢ)\| < \text{errorfactor} minᵢ \|r(ρᵢ)\|
  ```
  where $r(ρ)$ denotes the preconditioned SCF residual corresponding to density $ρ$.
  This means the best way to save memory is to reduce `errorfactor` to `1e3` or `100`,
  which reduces the effective history size.

[^CDLS21]: Chupin, Dupuy, Legendre, Séré. Math. Model. Num. Anal. **55**, 2785 (2021) dDOI [10.1051/m2an/2021069](https://doi.org/10.1051/m2an/2021069)
"""

#to be replaced by acclerated solver
function scf_anderson_solver(; m_start::Integer=1, kwargs...)
    function anderson(f, x0, info0; maxiter)
        T = eltype(x0)
        x = x0
        info = info0
        acceleration = AndersonAcceleration(; kwargs...)
        for i = 1:maxiter
            fx, info = f(x, info)
            if info.converged || info.timedout
                break
            end
            if i < m_start
                @debug "Skipping Anderson acceleration in iteration $i"
                x = fx
            else
                @debug "Using Anderson acceleration in iteration $i"
                residual = fx - x
                x = acceleration(x, one(T), residual)
            end
        end
        (; fixpoint=x, info)
    end
end

