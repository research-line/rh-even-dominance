import ResearchProofs.Projects.RhArtin.Spec

/- Local well-definedness for the exact public Euler-factor predicate.
   This file only reduces the global assertion to a single family of factors. -/
namespace ArtinHolomorphy
namespace ArtinLSeries
noncomputable section

open NumberField IsDedekindDomain
open scoped Pointwise

variable {K L : Type} [Field K] [NumberField K] [Field L] [NumberField L] [Algebra K L]
  {V : Type} [AddCommGroup V] [Module ℂ V]

local notation "Γ" => (L ≃ₐ[K] L)

omit [NumberField K] [NumberField L] in
lemma transport_inertia (ρ : Representation ℂ Γ V) (Q R : Ideal (𝓞 L))
    (τ : Γ) (ht : R = τ • Q) (x : V) (hx : x ∈ inertiaInvariants ρ Q) :
    ρ τ x ∈ inertiaInvariants ρ R := by
  change ∀ t : Q.inertia Γ, ρ t.val x = x at hx
  change ∀ u : R.inertia Γ, ρ u.val (ρ τ x) = ρ τ x
  rintro ⟨u, hu⟩
  change ρ u (ρ τ x) = ρ τ x
  change u ∈ R.inertia Γ at hu
  rw [ht, Ideal.inertia_smul] at hu
  obtain ⟨t, h, et⟩ := Subgroup.mem_map.mp hu
  have eq : u * τ = τ * t := by
    rw [← et]
    change τ * t * τ⁻¹ * τ = τ * t
    rw [inv_mul_cancel_right]
  rw [← Module.End.mul_apply, ← map_mul, eq, map_mul, Module.End.mul_apply]
  exact congrArg (ρ τ) (hx ⟨t, h⟩)

def moveInertia (ρ : Representation ℂ Γ V) (Q R : Ideal (𝓞 L))
    (τ : Γ) (ht : R = τ • Q) :
    inertiaInvariants ρ Q ≃ₗ[ℂ] inertiaInvariants ρ R where
  toFun x := ⟨ρ τ x, transport_inertia ρ Q R τ ht _ x.property⟩
  invFun y := ⟨ρ τ⁻¹ y, transport_inertia ρ R Q τ⁻¹
    (by rw [ht, inv_smul_smul]) _ y.property⟩
  left_inv x := by
    apply Subtype.ext
    change ρ τ⁻¹ (ρ τ x) = (x : V)
    rw [← Module.End.mul_apply, ← map_mul, inv_mul_cancel, map_one]
    rfl
  right_inv y := by
    apply Subtype.ext
    change ρ τ (ρ τ⁻¹ y) = (y : V)
    rw [← Module.End.mul_apply, ← map_mul, mul_inv_cancel, map_one]
    rfl
  map_add' x y := Subtype.ext (map_add (ρ τ) (x : V) (y : V))
  map_smul' c x := Subtype.ext (map_smul (ρ τ) c (x : V))

variable [IsGalois K L]

lemma frob_iff (v : HeightOneSpectrum (𝓞 K)) (Q : Ideal (𝓞 L))
    (hq : Q.under (𝓞 K) = v.asIdeal) (σ : Γ) :
    IsFrobeniusAt v σ Q ↔ IsArithFrobAt (𝓞 K) σ Q := by
  change (∀ x : 𝓞 L, σ • x - x ^ Nat.card (𝓞 K ⧸ v.asIdeal) ∈ Q) ↔
    (∀ x : 𝓞 L, σ • x - x ^ Nat.card (𝓞 K ⧸ Q.under (𝓞 K)) ∈ Q)
  rw [hq]


theorem local_exists (ρ : Representation ℂ Γ V) (v : HeightOneSpectrum (𝓞 K)) :
    ∃ P : ℂ → ℂ, IsEulerFactor ρ v P := by
  obtain ⟨Q, _, hQ, hv⟩ :=
    Ideal.exists_ideal_over_prime_of_isIntegral v.asIdeal (⊥ : Ideal (𝓞 L))
      (by rw [Ideal.under_bot]; exact bot_le)
  let : Q.IsPrime := hQ
  let : NeZero Q := ⟨by
    intro hz
    change Q = ⊥ at hz
    rw [hz, Ideal.under_bot] at hv
    exact v.ne_bot hv.symm⟩
  obtain ⟨σ, hs⟩ := IsArithFrobAt.exists_of_isInvariant (𝓞 K) Γ Q
  have stable : Q = σ • Q := (MulAction.mem_stabilizer_iff.mp hs.mem_stabilizer).symm
  let A : Module.End ℂ (inertiaInvariants ρ Q) :=
    (ρ σ).restrict (fun x hx => transport_inertia ρ Q Q σ stable x hx)
  refine ⟨fun z => LinearMap.det (1 - z • A), Q, hQ, hv, σ,
    (frob_iff v Q hv σ).mpr hs, A, ?_, ?_⟩
  · intro x
    rfl
  · intro z
    rfl

theorem local_unique (ρ : Representation ℂ Γ V) (v : HeightOneSpectrum (𝓞 K))
    {P P' : ℂ → ℂ} (h : IsEulerFactor ρ v P) (h' : IsEulerFactor ρ v P') : P = P' := by
  obtain ⟨Q, hQ, hv, σ, hσ, A, hA, p⟩ := h
  obtain ⟨R, hR, hw, σ', hσ', B, hB, p'⟩ := h'
  change Q.under (𝓞 K) = v.asIdeal at hv
  change R.under (𝓞 K) = v.asIdeal at hw
  obtain ⟨τ, ht⟩ := Algebra.IsInvariant.exists_smul_of_under_eq (𝓞 K) (𝓞 L) Γ Q R
    (hv.trans hw.symm)
  have hs := (frob_iff v Q hv σ).mp hσ
  have htau : IsArithFrobAt (𝓞 K) (τ * σ * τ⁻¹) R := by
    rw [ht]
    exact hs.conj τ
  have hu : (τ * σ * τ⁻¹) * σ'⁻¹ ∈ R.inertia Γ :=
    htau.mul_inv_mem_inertia ((frob_iff v R hw σ').mp hσ')
  let e := moveInertia ρ Q R τ ht
  have inter (x : inertiaInvariants ρ Q) : B (e x) = e (A x) := by
    have fix : ρ ((τ * σ * τ⁻¹) * σ'⁻¹) (B (e x)) = (B (e x) : V) :=
      (B (e x)).property ⟨_, hu⟩
    apply Subtype.ext
    rw [← fix, hB]
    change ρ ((τ * σ * τ⁻¹) * σ'⁻¹) (ρ σ' (ρ τ x)) = ρ τ (A x)
    rw [hA, ← Module.End.mul_apply, ← map_mul, inv_mul_cancel_right,
      ← Module.End.mul_apply, ← map_mul, inv_mul_cancel_right, map_mul, Module.End.mul_apply]
  funext z
  rw [p, p', ← LinearMap.det_conj (1 - z • A) e]
  congr 1
  apply LinearMap.ext
  intro x
  change e (e.symm x - z • A (e.symm x)) = x - z • B x
  rw [map_sub, map_smul, ← inter, e.apply_symm_apply]

theorem unique_local : UniqueLocalFactors := by
  intro K L _ _ _ _ _ _ V _ _ _ ρ v
  obtain ⟨P, hP⟩ := local_exists ρ v
  exact ⟨P, hP, fun _ hp => local_unique ρ v hp hP⟩

end
end ArtinLSeries

open ArtinLSeries

/-- All Euler factors exist and are unique. The analytic assertion remains to be proved. -/
theorem localReduction : LocalReduction := by
  refine ⟨unique_local, ?_, ?_⟩
  · intro h K L _ _ _ _ _ _ V _ _ _ ρ hV hi hn
    obtain ⟨hex, hprod⟩ := h K L V ρ hV hi hn
    choose P hP using hex
    exact ⟨P, hP, hprod P hP⟩
  · intro h K L _ _ _ _ _ _ V _ _ _ ρ hV hi hn
    obtain ⟨P, hP, hf⟩ := h K L V ρ hV hi hn
    refine ⟨fun v => ⟨P v, hP v⟩, ?_⟩
    intro P' hP'
    have hEq : P' = P := funext fun v => local_unique ρ v (hP' v) (hP v)
    rw [hEq]
    exact hf

end ArtinHolomorphy
