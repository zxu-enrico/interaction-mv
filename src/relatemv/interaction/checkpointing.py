"""Explicit retention policy, independent of validation frequency."""


def checkpoint_steps(total_steps, validation_every=0, requested=None):
    if total_steps<1 or validation_every<0:raise ValueError('Invalid training schedule')
    if requested is None:
        return tuple(sorted(set(range(validation_every,total_steps+1,validation_every)
                                if validation_every else ())|{total_steps}))
    values=tuple(requested)
    if (not values or any(type(v) is not int or v<1 or v>total_steps for v in values)
            or list(values)!=sorted(set(values)) or values[-1]!=total_steps):
        raise ValueError('Save steps must increase without duplicates and include the final requested step')
    return values


def validate_camera_frame(metadata, expected):
    # Historical six-view checkpoints predate this field and used the asset frame.
    actual=metadata.get('camera_frame','asset')
    if expected not in ('asset','source') or actual!=expected:
        raise ValueError(f'Checkpoint camera frame {actual!r} does not match requested {expected!r}')
