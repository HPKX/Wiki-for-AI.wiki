"ops.add(input, other)","mint.add(input, other, *, alpha=1)"
"ops.all(input, axis=None, keep_dims=False)","mint.all(input)
mint.all(input, dim, keepdim=False)"
"ops.amax(input, axis=None, keepdims=False, *, initial=None, where=None)","mint.amax(input, dim=(), keepdim=False)"
"ops.amin(input, axis=None, keepdims=False, *, initial=None, where=None)","mint.amin(input, dim=(), keepdim=False)"
"ops.any(input, axis=None, keep_dims=False)","mint.any(input)
mint.any(input, dim, keepdim=False)"
ops.arcsin(x),mint.arcsin(x)
"ops.argmin(input, axis=None, keepdims=False)","mint.argmin(input, dim=None, keepdim=False)"
"ops.argsort(input, axis=- 1, descending=False)","mint.argsort(input, dim=-1, descending=False, stable=False)"
"ops.bernoulli(input, p=0.5, seed=None)","mint.bernoulli(input, *, generator=None)"
"ops.bmm(input_x, mat2)","mint.bmm(input, mat2)"
"ops.cat(tensors, axis=0)","mint.cat(tensors, dim=0)"
"ops.chunk(input, chunks, axis=0)","mint.chunk(input, chunks, dim=0)"
"ops.concat(tensors, axis=0)","mint.concat(tensors, dim=0)"
"ops.count_nonzero(x, axis=(), keep_dims=False, dtype=mstype.int32)","mint.count_nonzero(input, dim=None)"
"ops.cummax(input, axis)","mint.cummax(input, dim)"
"ops.cummin(input, axis)","mint.cummin(input, dim)"
"ops.cumsum(x, axis, dtype=None)","mint.cumsum(input, dim, dtype=None)"
ops.diag(input),"mint.diag(input, diagonal=0)"
"ops.diff(x, n=1, axis=- 1, prepend=None, append=None)","mint.diff(input, n=1, dim=- 1, prepend=None, append=None)"
"ops.equal(input, other)","mint.equal(input, other)"
"ops.flatten(input, order='C', *, start_dim=1, end_dim=- 1)","mint.flatten(input, start_dim=0, end_dim=- 1)"
"ops.gather(input_params, input_indices, axis, batch_dims=0)","mint.gather(input, dim, index)"
"ops.index_add(x, indices, y, axis, use_lock=True, check_index_bound=True)","mint.index_add(input, dim, index, source, *, alpha=1)"
"ops.index_select(input, axis, index)","mint.index_select(input, dim, index)"
"ops.linspace(start, end, steps)","mint.linspace(start, end, steps, *, dtype=None)"
"ops.max(input, axis=None, keepdims=False, *, initial=None, where=None)","mint.max(input)
mint.max(input, dim, keepdim=False)"
"ops.median(input, axis=-1, keepdims=False)","mint.median(input, dim=None, keepdim=False)"
"ops.meshgrid(*inputs, indexing='xy')","mint.meshgrid(*tensors, indexing=None)"
"ops.min(input, axis=None, keepdims=False, *, initial=None, where=None)","mint.min(input)
mint.min(input, dim, keepdim=False)"
"ops.multinomial(input, num_samples, replacement=True, seed=None)","mint.multinomial(input, num_samples, replacement=False, *, generator=None)"
"ops.nansum(input, axis=None, keepdims=False, *, dtype=None)","mint.nansum(input, dim=None, keepdim=False, *, dtype=None)"
"ops.narrow(input, axis, start, length)","mint.narrow(input, dim, start, length)"
nn.AdaptiveMaxPool1d(output_size)(x),"mint.nn.AdaptiveMaxPool1d(output_size, return_indices=False)(input)"
"nn.AvgPool2d(kernel_size=1, stride=1, pad_mode='valid', padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None, data_format='NCHW')(x)","mint.nn.AvgPool2d(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)(input)"
"nn.AvgPool3d(kernel_size=1, stride=1, pad_mode='valid', padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)(x)","mint.nn.AvgPool3d(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)(input)"
"nn.BatchNorm1d(num_features, eps=1e-5, momentum=0.9, affine=True, gamma_init='ones', beta_init='zeros', moving_mean_init='zeros', moving_var_init='ones', use_batch_statistics=None, data_format='NCHW', dtype=mstype.float32)","mint.nn.BatchNorm1d(num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, dtype=None)(input)"
"nn.BatchNorm2d(num_features, eps=1e-5, momentum=0.9, affine=True, gamma_init='ones', beta_init='zeros', moving_mean_init='zeros', moving_var_init='ones', use_batch_statistics=None, data_format='NCHW', dtype=mstype.float32)(x)","mint.nn.BatchNorm2d(num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, dtype=None)(input)"
"nn.BatchNorm3d(num_features, eps=1e-5, momentum=0.9, affine=True, gamma_init='ones', beta_init='zeros', moving_mean_init='zeros', moving_var_init='ones', use_batch_statistics=None, dtype=mstype.float32)(x)","mint.nn.BatchNorm3d(num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, dtype=None)(input)"
"nn.BCELoss(weight=None, reduction='mean')(logits,labels)","mint.nn.BCELoss(weight=None, reduction='mean')(input,target)"
"nn.BCEWithLogitsLoss(reduction='mean', weight=None, pos_weight=None)(input,target)","mint.nn.BCEWithLogitsLoss(weight=None, reduction='mean', pos_weight=None)(input,target)"
"nn.ConstantPad1d(padding, value)(x)","mint.nn.ConstantPad1d(padding, value)(input)"
"nn.ConstantPad2d(padding, value)(x)","mint.nn.ConstantPad2d(padding, value)(input)"
"nn.ConstantPad3d(padding, value)(x)","mint.nn.ConstantPad3d(padding, value)(input)"
"nn.Conv1d(in_channels, out_channels, kernel_size, stride=1, pad_mode='same', padding=0, dilation=1, group=1, has_bias=False, weight_init=None, bias_init=None, dtype=mstype.float32)(x)","mint.nn.Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', dtype=None)(input)"
"nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, pad_mode='same', padding=0, dilation=1, group=1, has_bias=False, weight_init=None, bias_init=None, data_format='NCHW', dtype=mstype.float32)(x)","mint.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', dtype=None)(input)"
"nn.Conv3d(in_channels, out_channels, kernel_size, stride=1, pad_mode='same', padding=0, dilation=1, group=1, has_bias=False, weight_init=None, bias_init=None, data_format='NCDHW', dtype=mstype.float32)(x)","mint.nn.Conv3d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', dtype=None)(input)"
"nn.Conv2dTranspose(in_channels, out_channels, kernel_size, stride=1, pad_mode='same', padding=0, output_padding=0, dilation=1, group=1, has_bias=False, weight_init=None, bias_init=None, dtype=mstype.float32)(x)","mint.nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1, bias=True, dilation=1, padding_mode='zeros', dtype=None)(input)"
"nn.CosineEmbeddingLoss(margin=0.0, reduction='mean')(logits_x1,logits_x2,labels)","mint.nn.CosineEmbeddingLoss(margin=0.0, reduction='mean')(input1,input2,target)"
"nn.CrossEntropyLoss(weight=None, ignore_index=-100, reduction='mean', label_smoothing=0.0)(logits,labels)","mint.nn.CrossEntropyLoss(weight=None, ignore_index=-100, reduction='mean', label_smoothing=0.0)(input,target)"
"nn.Dropout(keep_prob=0.5, p=None, dtype=mstype.float32)(x)","mint.nn.Dropout(p=0.5, inplace=False)(input)"
nn.ELU(alpha=1.0)(x),"mint.nn.ELU(alpha=1.0, inplace=False)(input)"
"nn.Embedding(vocab_size, embedding_size, use_one_hot=False, embedding_table='normal', dtype=mstype.float32, padding_idx=None)","mint.nn.Embedding(num_embeddings, embedding_dim, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False, _weight=None, _freeze=False, dtype=None)"
"ops.adaptive_max_pool1d(input, output_size)","mint.nn.functional.adaptive_max_pool1d(input, output_size, return_indices=False)"
"ops.avg_pool1d(input_x, kernel_size=1, stride=1, padding=0, ceil_mode=False, count_include_pad=True)","mint.nn.functional.avg_pool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True)"
"ops.avg_pool2d(input_x, kernel_size=1, stride=1, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=0)","mint.nn.functional.avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)["
"ops.avg_pool3d(input_x, kernel_size=1, stride=1, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=0)","mint.nn.functional.avg_pool3d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)"
"ops.batch_norm(input_x, running_mean, running_var, weight, bias, training=False, momentum=0.1, eps=1e-5)","mint.nn.functional.batch_norm(input, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-5)"
"ops.binary_cross_entropy(logits, labels, weight=None, reduction='mean')","mint.nn.functional.binary_cross_entropy(input, target, weight=None, reduction='mean')"
"ops.binary_cross_entropy_with_logits(input, target, weight=None, pos_weight=None, reduction='mean')","mint.nn.functional.binary_cross_entropy_with_logits(input, target, weight=None, reduction='mean', pos_weight=None)"
"ops.conv1d(input, weight, bias=None, stride=1, pad_mode='valid', padding=0, dilation=1, groups=1)","mint.nn.functional.conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)"
"ops.conv1d(input, weight, bias=None, stride=1, pad_mode='valid', padding=0, dilation=1, groups=1)","mint.nn.functional.conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)"
"ops.conv1d(input, weight, bias=None, stride=1, pad_mode='valid', padding=0, dilation=1, groups=1)","mint.nn.functional.conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)"
"ops.dropout(input, p=0.5, training=True, seed=None)","mint.nn.functional.dropout(input, p=0.5, training=True, inplace=False)"
"ops.elu(input_x, alpha=1.0)","mint.nn.functional.elu(input, alpha=1.0, inplace=False)"
"ops.gelu(input, approximate='none')","mint.nn.functional.gelu(input, *, approximate='none')"
"ops.glu(x, axis=-1)","mint.nn.functional.glu(input, dim=-1)"
"ops.kl_div(logits, labels, reduction='mean')","mint.nn.functional.kl_div(input, target, reduction='mean', log_target=False)"
"ops.leaky_relu(input, alpha=0.2)","mint.nn.functional.leaky_relu(input, negative_slope=0.01)"
"ops.dense(input, weight, bias=None)","mint.nn.functional.linear(input, weight, bias=None)"
"ops.log_softmax(logits, axis=-1)","mint.nn.functional.log_softmax(input, dim=None, *, dtype=None)"
"ops.max_pool2d(x, kernel_size, stride=None, padding=0, dilation=1, return_indices=False, ceil_mode=False)","mint.nn.functional.max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)"
"ops.max_unpool2d(x, indices, kernel_size, stride=None, padding=0, output_size=None)","mint.nn.functional.max_unpool2d(input, indices, kernel_size, stride=None, padding=0, output_size=None)"
"ops.nll_loss(inputs, target, weight=None, ignore_index=- 100, reduction='mean', label_smoothing=0.0)","mint.nn.functional.nll_loss(input, target, weight=None, ignore_index=- 100, reduction='mean')"
"ops.one_hot(indices, depth, on_value=1, off_value=0, axis=-1)","mint.nn.functional.one_hot(tensor, num_classes=-1)"
"ops.pad(input_x, padding, mode='constant', value=None)","mint.nn.functional.pad(input, pad, mode='constant', value=None)"
ops.relu6(x),"mint.nn.functional.relu6(input, inplace=False)"
ops.selu(input_x),mint.nn.functional.selu(input)
ops.silu(input),"mint.nn.functional.silu(input, inplace=False)"
"ops.smooth_l1_loss(input, target, beta=1.0, reduction='none')","mint.nn.functional.smooth_l1_loss(input, target, reduction='mean', beta=1.0)"
"ops.softmax(input, axis=- 1, *, dtype=None)","mint.nn.functional.softmax(input, dim=None, dtype=None)"
"ops.threshold(input, thr, value)","mint.nn.functional.threshold(input, threshold, value, inplace=False)"
nn.GELU(approximate=True)(x),mint.nn.GELU(approximate='none')(input)
"nn.GroupNorm(num_groups, num_channels, eps=1e-05, affine=True, gamma_init='ones', beta_init='zeros', dtype=mstype.float32)(x)","mint.nn.GroupNorm(num_groups, num_channels, eps=1e-05, affine=True, dtype=None)(input)"
nn.HShrink(lambd=0.5)(input),mint.nn.Hardshrink(lambd=0.5)(input)
nn.HSigmoid()(input),mint.nn.Hardsigmoid()(input)
nn.HSwish()(input),mint.nn.Hardswish()(input)
"nn.KLDivLoss(reduction='mean')(logits,labels)","mint.nn.KLDivLoss(reduction='mean', log_target=False)(input,target)"
"nn.LayerNorm(normalized_shape, begin_norm_axis=- 1, begin_params_axis=- 1, gamma_init='ones', beta_init='zeros', epsilon=1e-7, dtype=mstype.float32)(x)","mint.nn.LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True, bias=True, dtype=None)(x)"
"nn.Dense(in_channels, out_channels, weight_init=None, bias_init=None, has_bias=True, activation=None, dtype=mstype.float32)(x)","mint.nn.Linear(in_features, out_features, bias=True, weight_init=None, bias_init=None, dtype=None)(x)"
nn.LogSigmoid()(x),mint.nn.LogSigmoid()(input)
nn.LogSoftmax(axis=-1)(x),mint.nn.LogSoftmax(dim=None)(x)
"nn.MaxUnpool2d(kernel_size, stride=None, padding=0)(x, indices,output_size)","mint.nn.MaxUnpool2d(kernel_size, stride=None, padding=0)(input,indices,output_size)"
nn.Mish()(input_x),mint.nn.Mish()(input)
"nn.NLLLoss(weight=None, ignore_index=- 100, reduction='mean')(logits,labels)","mint.nn.NLLLoss(weight=None, ignore_index=- 100, reduction='mean')(input,target)"
"nn.PReLU(channel=1, w=0.25)(x)","mint.nn.PReLU(num_parameters=1, init=0.25, dtype=None)(input)"
nn.ReflectionPad1d(padding)(x),mint.nn.ReflectionPad1d(padding)(input)
nn.ReflectionPad2d(padding)(x),mint.nn.ReflectionPad2d(padding)(input)
nn.ReflectionPad3d(padding)(x),mint.nn.ReflectionPad3d(padding)(input)
nn.ReLU6()(x),mint.nn.ReLU6(inplace=False)(input)
nn.ReplicationPad1d(padding)(x),mint.nn.ReplicationPad1d(padding)(input)
nn.ReplicationPad2d(padding)(x),mint.nn.ReplicationPad2d(padding)(input)
nn.ReplicationPad3d(padding)(x),mint.nn.ReplicationPad3d(padding)(input)
nn.SeLU()(input_x),mint.nn.SELU()(input)
nn.Sigmoid()(x),mint.nn.Sigmoid()(input)
nn.SiLU()(input),mint.nn.SiLU(inplace=False)(input)
"nn.SmoothL1Loss(beta=1.0, reduction='none')(logits,labels)","mint.nn.SmoothL1Loss(reduction='mean', beta=1.0)(input, target)"
nn.Softmax(axis=-1)(input),mint.nn.Softmax(dim=None)(input)
"nn.SyncBatchNorm(num_features, eps=1e-5, momentum=0.9, affine=True, gamma_init='ones', beta_init='zeros', moving_mean_init='zeros', moving_var_init='ones', use_batch_statistics=None, process_groups=None, dtype=mstype.float32)(x)","mint.nn.SyncBatchNorm(num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, process_group=None, dtype=None)(x)"
nn.Tanh()(x),mint.nn.Tanh()(input)
"nn.Threshold(threshold, value)(input_x)","mint.nn.Threshold(threshold, value, inplace=False)"
"nn.Unfold(ksizes, strides, rates, padding='valid')(x)","mint.nn.Unfold(kernel_size, dilation=1, padding=0, stride=1)(input)"
nn.ZeroPad2d(padding)(x),mint.nn.ZeroPad2d(padding)(input)
"ops.norm(A, ord=None, dim=None, keepdim=False, *, dtype=None)","mint.norm(input, p='fro', dim=None, keepdim=False, *, dtype=None)"
"ops.normal(shape, mean, stddev, seed=None)","mint.normal(mean, std, *, generator=None)"
"ops.ones(shape, dtype=None)","mint.ones(size, *, dtype=None)"
"nn.Adam(params, learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, use_locking=False, use_nesterov=False, weight_decay=0.0, loss_scale=1.0, use_amsgrad=False, **kwargs)(gradients)","mint.optim.Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False, *, maximize=False)(gradients )"
"nn.SGD(params, learning_rate=0.1, momentum=0.0, dampening=0.0, weight_decay=0.0, nesterov=False, loss_scale=1.0)(gradients)","mint.optim.SGD(params, lr, momentum=0, dampening=0, weight_decay=0, nesterov=False, *, maximize=False)(gradients)"
"ops.permute(input, axis)","mint.permute(input, dims)"
"ops.prod(input, axis=None, keep_dims=False, dtype=None)","mint.prod(input, *, dtype=None)
mint.prod(input, dim, keepdim=False, *, dtype=None)"
"ops.rand(*size, dtype=None, seed=None)","mint.rand(*size, generator=None, dtype=None, device=None)"
"ops.rand_like(input, seed=None, *, dtype=None)","mint.rand_like(input, *, dtype=None, device=None)"
"ops.randint(low, high, size, seed=None, *, dtype=None)","mint.randint(low=0, high, size, *, generator=None, dtype=None, device=None)"
"ops.randint_like(input, low, high, seed=None, *, dtype=None)","mint.randint_like(input, low=0, high, *, dtype=None, device=None)"
"ops.randn(*size, dtype=None, seed=None)","mint.randn(*size, generator=None, dtype=None, device=None)"
"ops.randn_like(input, seed=None, *, dtype=None)","mint.randn_like(input, *, dtype=None, device=None)"
"ops.randperm(n, seed=0, offset=0, dtype=mstype.int64)","mint.randperm(n, *, generator=None, dtype=mstype.int64)"
"ops.repeat_interleave(input, repeats, axis=None)","mint.repeat_interleave(input, repeats, dim=None, *, output_size=None)"
"ops.scatter(input, axis, index, src)","mint.scatter(input, dim, index, src)"
"ops.scatter_add(input_x, indices, updates)","mint.scatter_add(input, dim, index, src)"
"ops.select(condition, input, other)","mint.select(input, dim, index)"
"ops.sort(input_x, axis=- 1, descending=False)","mint.sort(input, *, dim=- 1, descending=False, stable=False)"
"ops.split(tensor, split_size_or_sections, axis=0)","mint.split(tensor, split_size_or_sections, dim=0)"
ops.sqrt(x),mint.sqrt(input)
"ops.squeeze(input, axis=None)","mint.squeeze(input, dim)"
"ops.stack(tensors, axis=0)","mint.stack(tensors, dim=0)"
"ops.std(input, axis=None, ddof=0, keepdims=False)","mint.std(input, dim=None, *, correction=1, keepdim=False)"
"ops.std_mean(input, axis=None, ddof=0, keepdims=False)","mint.std_mean(input, dim=None, *, correction=1, keepdim=False)"
"ops.sub(input, other)","mint.sub(input, other, *, alpha=1)"
"ops.topk(input, k, dim=None, largest=True, sorted=True)","mint.topk(input, k, dim=-1, largest=True, sorted=True)"
ops.trace(input),mint.trace(input)
"ops.transpose(input, dims)","mint.transpose(input, dim0, dim1)"
ops.unique(input),"mint.unique(input, sorted=True, return_inverse=False, return_counts=False, dim=None)"
"ops.var(input, axis=None, ddof=0, keepdims=False)","mint.var(input, dim=None, *, correction=1, keepdim=False)"
"ops.var_mean(input, axis=None, ddof=0, keepdims=False)","mint.var_mean(input, dim=None, *, correction=1, keepdim=False)"
"ops.where(condition, input, other)","mint.where(condition, input, other)
mindspore.mint.where(condition)"
"ops.zeros(size, dtype=None)","mint.zeros(size, *, dtype=None)"
