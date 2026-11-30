"""Identity of the calibrated view and checkpoint for full 1:1 scheduling."""
import hashlib


def view_key(view):
    return '|'.join(map(str,(getattr(view,'uid',''),getattr(view,'image_name',''),
                             float(view.time),view.image_width,view.image_height)))


def model_hash(pipeline):
    """Bind deployment to weights, Gaussians, embeddings and render settings."""
    digest = hashlib.sha256()
    p = pipeline.prepared
    tensors = (pipeline.base + [pipeline.embeddings,pipeline.background,p.offset] +
               list(p.network.parameters()))
    for tensor in tensors:
        value = tensor.detach().contiguous().cpu()
        digest.update(str((str(value.dtype),tuple(value.shape))).encode())
        digest.update(value.numpy().tobytes())
    digest.update(str((pipeline.degree,pipeline.scale_modifier,p.branches,p.heads,
                       p.coefficient,p.delayed_coefficient,
                       [tuple(table.shape) for table in p.tables])).encode())
    return digest.hexdigest()
