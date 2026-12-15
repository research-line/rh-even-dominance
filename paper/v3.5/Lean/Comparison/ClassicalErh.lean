import ScaleErh

/- Passage from the December statement to the classical Riemann hypothesis.
   Only the rational specialization and the elementary open strip lemma
   in OpenAI's Rational module are used in 'ofDecember'. -/
set_option autoImplicit false
set_option relaxedAutoImplicit false
open OAI.NumberTheory.ExtendedRiemannHypothesis

namespace DecemberAtQ

theorem ofDecember (H : ExtendedRiemannHypothesis.Statement) : RiemannHypothesis := by
  have hzeta : ErhComparison.PublicTest.IsDedekindZeta ℚ riemannZeta := by
    refine ⟨?_, fun s hs => (dedekindZeta_rat hs).symm⟩
    exact fun s hs => (differentiableAt_riemannZeta (show s ≠ 1 from hs)).differentiableWithinAt
  have strip := (ErhComparison.public_iff.mp H).2
  intro s zero ordinary _
  obtain ⟨lo, hi⟩ := nontrivial_zero_in_strip zero ordinary
  exact strip ℚ riemannZeta hzeta s lo hi zero

theorem classicalRH : RiemannHypothesis :=
  ofDecember ExtendedRiemannHypothesis.statement

end DecemberAtQ

#check DecemberAtQ.classicalRH
#print axioms DecemberAtQ.ofDecember
#print axioms DecemberAtQ.classicalRH
