"""Bounded producer feedback; fragment counts do not inspect EDF internals."""

FRAGMENT_REVIEW_THRESHOLD = 50


def review_fragmentation(**counts):
    if any(value is not None and (type(value) is not int or value < 0)
           for value in counts.values()):
        raise ValueError('Fragment counts must be nonnegative integers or unknown (None)')
    triggered = [name for name, value in counts.items()
                 if value is not None and value >= FRAGMENT_REVIEW_THRESHOLD]
    result = dict(schema='furyno5.fragmentation-review.v1', threshold=FRAGMENT_REVIEW_THRESHOLD,
                  status='review_required' if triggered else 'not_triggered',
                  counts=counts, triggered_by=triggered, policy_compliance='not_established',
                  scope='Producer regions/plan/dispatch counts; not EDF internal tiles or NPU Tasks')
    if triggered:
        result.update(code='FRAGMENTATION_REVIEW_REQUIRED',
            message='50 or more fragments observed. This requires policy review; count alone does not prove a violation.',
            next_action='Verify whole-region attempts, then balanced semantic bisection of failed regions; '
                        'retain successes and repeat only failed children. Keep unresolved/budget-limited '
                        'regions pending. Compare actual runtime calls; merged EDFs are not joint TCL compilation.',
            reference='docs/COARSE_GRAPH_COMPILATION.md#fragmentation-review')
    return result
