import ResearchProofs.Projects.RhArtin.Proof
import Mathlib.LinearAlgebra.Trace
import Mathlib.LinearAlgebra.Matrix.Charpoly.Coeff
import Mathlib.LinearAlgebra.Charpoly.Basic

/- A trace-series reconstruction of the local definitions in the November archive.
   The December predicate is imported unchanged via RhArtin.Spec. -/
noncomputable section

open NumberField IsDedekindDomain
open ArtinHolomorphy ArtinHolomorphy.ArtinLSeries

namespace ArtinProduct

variable {K L : Type} [Field K] [NumberField K] [Field L] [NumberField L] [Algebra K L]
  {V : Type} [AddCommGroup V] [Module ℂ V]


/-- Exactly the choices in IsEulerFactor, without the output function. -/
structure Datum (ρ : Representation ℂ (L ≃ₐ[K] L) V) (v : HeightOneSpectrum (𝓞 K)) where
  Q : Ideal (𝓞 L)
  prime : Q.IsPrime
  overEq : Q.comap (algebraMap (𝓞 K) (𝓞 L)) = v.asIdeal
  σ : (L ≃ₐ[K] L)
  frob : IsFrobeniusAt v σ Q
  A : Module.End ℂ (inertiaInvariants ρ Q)
  onFix : ∀ x : inertiaInvariants ρ Q, (A x : V) = ρ σ x

variable {ρ : Representation ℂ (L ≃ₐ[K] L) V} {v : HeightOneSpectrum (𝓞 K)} [FiniteDimensional ℂ V]

def avg (d : Datum ρ v) (m : ℕ) : ℂ :=
  (Nat.card (d.Q.inertia (L ≃ₐ[K] L)) : ℂ)⁻¹ *
    ∑ᶠ i : d.Q.inertia (L ≃ₐ[K] L), LinearMap.trace ℂ V (ρ (d.σ ^ m * i.val))

def term (D : ∀ v, Datum ρ v) (s : ℂ) (v : HeightOneSpectrum (𝓞 K)) (m : ℕ) : ℂ :=
  avg (D v) m * ((Ideal.absNorm v.asIdeal : ℂ) ^ (-s)) ^ m / (m : ℂ)

def traceL (D : ∀ v, Datum ρ v) (s : ℂ) : ℂ :=
  Complex.exp (∑' v, ∑' m, term D s v m)

def LocalAndHalfPlane : Prop :=
  ∀ (K L : Type) [Field K] [NumberField K] [Field L] [NumberField L] [Algebra K L]
    [IsGalois K L] (V : Type) [AddCommGroup V] [Module ℂ V] [FiniteDimensional ℂ V]
    (ρ : Representation ℂ (L ≃ₐ[K] L) V),
    Nonempty (∀ v, Datum ρ v) ∧
    (∀ v, ∀ d : Datum ρ v,
      (∀ m : ℕ, avg d m = LinearMap.trace ℂ _ (d.A ^ m)) ∧
      (∀ P, IsEulerFactor ρ v P ↔ ∀ z, P z = d.A.charpoly.reverse.eval z)) ∧
    (∀ D : ∀ v, Datum ρ v,
      DifferentiableOn ℂ (traceL D) {s : ℂ | 1 < s.re} ∧
      ∀ s : ℂ, 1 < s.re →
        Summable (fun p : HeightOneSpectrum (𝓞 K) × ℕ => ‖term D s p.1 p.2‖) ∧
        traceL D s ≠ 0 ∧
        ∀ P : HeightOneSpectrum (𝓞 K) → ℂ → ℂ, (∀ v, IsEulerFactor ρ v (P v)) →
        HasProd (fun v => (P v ((Ideal.absNorm v.asIdeal : ℂ) ^ (-s)))⁻¹) (traceL D s))

def ContinueTrace : Prop :=
  ∀ (K L : Type) [Field K] [NumberField K] [Field L] [NumberField L] [Algebra K L]
    [IsGalois K L] (V : Type) [AddCommGroup V] [Module ℂ V] [FiniteDimensional ℂ V]
    (ρ : Representation ℂ (L ≃ₐ[K] L) V), Nontrivial V →
    (∀ W : Submodule ℂ V, (∀ g, ∀ x ∈ W, ρ g x ∈ W) → W = ⊥ ∨ W = ⊤) →
    (∃ g, ρ g ≠ 1) →
    ∃ D : ∀ v, Datum ρ v, ∃ f : ℂ → ℂ, Differentiable ℂ f ∧
      ∀ s : ℂ, 1 < s.re → f s = traceL D s

def ProductBridge : Prop :=
  LocalAndHalfPlane ∧ (ArtinHolomorphy.Statement ↔ ContinueTrace)

end ArtinProduct
