import Mathlib

/-! WP3 step 2. The second law applied to the ripples of the edge's metric. -/
namespace EdgeSecondLaw

/-- Every displacement costs work iff the inertia and the stiffness are both positive. -/
theorem work_pos_iff {M K : ℝ} :
    (∀ q p : ℝ, (q ≠ 0 ∨ p ≠ 0) → 0 < p ^ 2 / (2 * M) + K * q ^ 2 / 2) ↔ 0 < M ∧ 0 < K := by
  constructor
  · intro h
    have h1 := h 0 1 (Or.inr one_ne_zero)
    have h2 := h 1 0 (Or.inl one_ne_zero)
    norm_num at h1 h2
    exact ⟨h1, h2⟩
  · rintro ⟨hM, hK⟩ q p (hq | hp)
    · have : 0 < q ^ 2 := by positivity
      positivity
    · have : 0 < p ^ 2 := by positivity
      positivity

/-- A negative-energy ripple in contact with ordinary matter: passing energy to the matter always
raises the total entropy, so no state is an equilibrium. -/
theorem no_equilibrium {S₁ S₂ : ℝ → ℝ} (h₁ : StrictMono S₁) (h₂ : StrictAnti S₂) (E x d : ℝ)
    (hd : 0 < d) : S₁ x + S₂ (E - x) < S₁ (x + d) + S₂ (E - (x + d)) :=
  add_lt_add (h₁ (by linarith)) (h₂ (by linarith))

/-- Such a ripple yields any amount of work. -/
theorem unlimited_work (w W : ℝ) (hW : 0 ≤ W) : ∃ q p : ℝ, -(p ^ 2 + w ^ 2 * q ^ 2) / 2 = -W :=
  ⟨0, Real.sqrt (2 * W), by rw [Real.sq_sqrt (by linarith)]; ring⟩

/-- Positive edge energy is the same statement as an axis that curves inward. -/
theorem edge_energy_pos_iff {κ2 A' : ℝ} (hk : 0 < κ2) : 0 < -3 * A' / κ2 ↔ A' < 0 := by
  rw [div_pos_iff_of_pos_right hk]
  constructor <;> intro h <;> linarith

end EdgeSecondLaw
#print axioms EdgeSecondLaw.work_pos_iff
#print axioms EdgeSecondLaw.no_equilibrium
#print axioms EdgeSecondLaw.unlimited_work
#print axioms EdgeSecondLaw.edge_energy_pos_iff
