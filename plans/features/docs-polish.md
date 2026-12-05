should specify the type contracts between module seams

Models:
Output Object Named Tuples (defined in model file) ( can be imported, but model file is saved as training artifact to garuantee resumes, importing makes that fragile)

e.g: classifierrs output logits (and probs if desired)

this is handed to the torch dataloader's collate_fn and stacked into a batch

the engine then moves all attributes of the named tuple to the device, it is output attribute/type agnostic

the strategy is not agnostic, it likely requires x at least as attribute on the batch object but this may vary

the strategy is then able to hand the tuple object directly to the loss function, with the model output, so the loss function internally accesses batch.y and output.logits (for CE-logits for example)

