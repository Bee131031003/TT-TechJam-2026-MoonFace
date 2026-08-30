# Tiered Around-Budget Scoring Design

## Goal

Replace the bucketed scoring for an `around` budget with a deterministic,
continuous adjustment. Products closer to the requested price receive a larger
bonus, the adjustment reaches zero at a price-tier-specific acceptance
boundary, and products beyond that boundary receive a progressively larger
penalty.

This change applies only to `around` budgets. One-sided `maximum` budgets keep
their existing compatible/violation behavior.

## Acceptance tiers

Select the acceptance fraction from the requested target budget, not from the
candidate product price:

| Target budget | Acceptance fraction |
| --- | ---: |
| `0 < target < 1,000` | 35% |
| `1,000 <= target < 10,000` | 25% |
| `target >= 10,000` | 15% |

Exactly `1,000` belongs to the medium tier and exactly `10,000` belongs to the
large tier. The resulting discontinuity at each tier boundary is intentional:
the tiers favor a simple, explainable policy over interpolating between them.

## Adjustment curve

For a valid product price `price`, requested target `target`, selected
acceptance fraction `a`, configured compatible boost `boost`, and configured
violation penalty `penalty`, calculate:

```text
relative_distance = abs(price - target) / target
```

The compatible strength is:

```text
max(0, 1 - relative_distance / a)
```

The violation strength is:

```text
min(max((relative_distance - a) / a, 0), 1)
```

The final budget contribution is:

```text
boost * compatible_strength - penalty * violation_strength
```

With the existing defaults (`boost = 0.15`, `penalty = 0.30`), the curve has
these anchors:

| Relative distance | Budget contribution |
| ---: | ---: |
| 0 | +0.15 |
| `a / 2` | +0.075 |
| `a` | 0 |
| `1.5 * a` | -0.15 |
| `2 * a` or greater | -0.30 |

This makes the curve continuous at the acceptance boundary and caps the
penalty so budget cannot grow without bound relative to other ranking signals.

## Examples

| Target | Tier | Zero-adjustment boundaries | Full-penalty boundaries |
| ---: | ---: | ---: | ---: |
| 500 | 35% | 325 and 675 | 150 and 850 |
| 5,000 | 25% | 3,750 and 6,250 | 2,500 and 7,500 |
| 20,000 | 15% | 17,000 and 23,000 | 14,000 and 26,000 |

Values between the listed anchors are scored linearly.

## Configuration and integration

The three acceptance fractions and the two target-budget tier boundaries must
be explicit `ScoringConfig` values. Signal extraction may continue returning
floating-point `budget_compatible` and `budget_violation` strengths; the base
scorer will continue applying the configured boost and penalty. No change is
required to the final sorting or tie-breaking policy.

The target budget and catalog price are assumed to use the same currency and
units. Currency conversion is outside this change.

## Invalid and missing values

- A missing or nonnumeric product price remains neutral.
- A negative product price is treated as invalid and remains neutral.
- A nonpositive target remains neutral to avoid division by zero or a
  meaningless relative distance.
- A product price of zero is valid and follows the same curve.

## Testing

Unit tests must cover:

- tier selection immediately below, at, and immediately above `1,000` and
  `10,000`;
- the exact target, half-acceptance, acceptance, one-and-a-half-acceptance,
  twice-acceptance, and beyond-twice-acceptance anchors for every tier;
- symmetric scoring above and below the target when both prices are valid;
- missing, nonnumeric, and negative prices and nonpositive targets;
- unchanged behavior for `maximum` budgets; and
- ranking nearer prices above farther prices when all non-budget signals are
  equal.

After unit tests pass, run the local evaluator and compare Hit Rate@10, MRR,
MTTC, scenario metrics, and the technical score with the current result. The
new curve is accepted only on evidence from those metrics; smoothness alone
does not guarantee a ranking improvement.
