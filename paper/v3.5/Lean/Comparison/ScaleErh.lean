import ResearchProofs.Projects.RhErh.Proof
import OAI.NumberTheory.ExtendedRiemannHypothesis.Primes.Theorem
import OAI.NumberTheory.ExtendedRiemannHypothesis.Primes.Digit.Exists
import OAI.NumberTheory.ExtendedRiemannHypothesis.Activation.Theorem
import OAI.NumberTheory.ExtendedRiemannHypothesis.Comparison.UnboundedGain

/- The four major inputs are from OpenAI's family 384. This file gives a
   different final step, with a uniform assertion about Galois elements.
   It does not import the comparison conclusion or the main theorem.
   Build separately from CompareErh.lean. See NOTICE.md for attribution. -/
set_option autoImplicit false
set_option relaxedAutoImplicit false

open Filter OAI.NumberTheory.ExtendedRiemannHypothesis
open OAI.NumberTheory.ExtendedRiemannHypothesis.Primes

namespace ScaleExclusion

theorem uniform {K : Type} [Field K] [NumberField K] [IsGalois ℚ K]
    (distribution : Chebotarev K) (Q : DigitPrime K) (size : 1000000 ≤ Q.q)
    (param : ScaleParams) :
    ∀ᶠ s in Scale.large Q.q param, ∀ h : Gal(K/ℚ), ¬s.Excess h := by
  obtain ⟨H, J, estimate⟩ := arithmeticBound K distribution Q
  obtain ⟨C, realize⟩ := gainLowerBound K Q size param H J
  apply Filter.eventually_all.mpr
  intro h
  obtain ⟨b, upper⟩ := estimate param h C
  filter_upwards [upper, realize (b + 1)] with s cap exampleData
  intro excess
  rcases exampleData with ⟨_, _, _, _, _, _, _, _, _, _, admissible, lower⟩
  have wrong : b + 1 ≤ b := lower.trans (cap excess admissible)
  exact (lt_add_one b).not_ge wrong

end ScaleExclusion

namespace ExtendedRiemannHypothesis

theorem statement : Statement := by
  apply ErhComparison.internal_iff.mpr
  by_contra fail
  obtain ⟨K, _, _, _, distribution, recurrence⟩ := primeTarget fail
  obtain ⟨Q, hQ⟩ := hasDigitPrimes K 1000000
  obtain ⟨h, p, many⟩ := recurrence Q.q Q.prime_q
  have ban := ScaleExclusion.uniform distribution Q hQ.le p
  exact many (ban.mono (fun _ avoids => avoids h))

end ExtendedRiemannHypothesis

#check ExtendedRiemannHypothesis.statement
#check ScaleExclusion.uniform
#print axioms ScaleExclusion.uniform
#print axioms ExtendedRiemannHypothesis.statement
