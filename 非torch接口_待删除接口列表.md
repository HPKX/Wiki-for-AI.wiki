"ops.fill(type, shape, value)"
"ops.move_to(input, to='CPU', blocking=True)"
"ops.multinomial_with_replacement(x, seed, offset, numsamples, replacement=False)"
"ops.standard_normal(shape, seed=None)"
"ops.batch_to_space_nd(input_x, block_shape, crops)"
ops.deepcopy(input_x)
ops.dyn_shape(input_x)
"ops.expand_dims(input_x, axis)"
"ops.gather_nd(input_x, indices)"
"ops.index_fill(x, axis, index, value)"
"ops.inplace_add(x, v, indices)"
"ops.inplace_index_add(var, indices, updates, axis)"
"ops.inplace_sub(x, v, indices)"
"ops.inplace_update(x, v, indices)"
"ops.masked_fill(input_x, mask, value)"
ops.population_count(input_x)
"ops.repeat_elements(x, rep, axis=0)"
"ops.reverse_sequence(x, seq_lengths, seq_dim, batch_dim=0)"
"ops.scatter_nd(indices, updates, shape)"
"ops.sequence_mask(lengths, maxlen=None)"
"ops.shuffle(x, seed=None)"
"ops.slice(input_x, begin, size)"
"ops.slice_scatter(input, src, axis=0, start=None, end=None, step=1)"
"ops.space_to_batch_nd(input_x, block_size, paddings)"
"ops.sparse_segment_mean(x, indices, segment_ids)"
"ops.strided_slice(input_x, begin, end, strides, begin_mask=0, end_mask=0, ellipsis_mask=0, new_axis_mask=0, shrink_axis_mask=0)"
"ops.tensor_scatter_add(input_x, indices, updates)"
"ops.tensor_scatter_div(input_x, indices, updates)"
"ops.tensor_scatter_max(input_x, indices, updates)"
"ops.tensor_scatter_min(input_x, indices, updates)"
"ops.tensor_scatter_mul(input_x, indices, updates)"
"ops.tensor_scatter_sub(input_x, indices, updates)"
"ops.tensor_scatter_elements(input_x, indices, updates, axis=0, reduction='none')"
"ops.unsorted_segment_max(x, segment_ids, num_segments)"
"ops.unsorted_segment_min(x, segment_ids, num_segments)"
"ops.unsorted_segment_prod(x, segment_ids, num_segments)"
"ops.unsorted_segment_sum(input_x, segment_ids, num_segments)"
"ops.unstack(input_x, axis=0)"
"ops.cast(input, dtype)"
ops.is_tensor(obj)
"ops.clip_by_global_norm(x, clip_norm=1.0, use_norm=None)"
"ops.clip_by_value(x, clip_value_min=None, clip_value_max=None)"
"ops.clip_by_norm(x, max_norm, norm_type=2.0, error_if_nonfinite=False)"
ops.accumulate_n(x)
ops.bessel_k0(x)
ops.bessel_k0e(x)
ops.bessel_k1(x)
ops.bessel_k1e(x)
"ops.floor_div(x, y)"
"ops.floor_mod(x, y)"
ops.invert(x)
"ops.truncate_div(x, y)"
"ops.xdivy(x, y)"
"ops.approximate_equal(x, y, tolerance=1e-5)"
"ops.intopk(x1, x2, k)"
"ops.batch_dot(x1, x2, axes=None)"
"ops.matrix_band_part(x, lower, upper)"
"ops.matrix_solve(matrix, rhs, adjoint=False)"
"ops.matrix_diag(x, k=0, num_rows=- 1, num_cols=- 1, padding_value=0, align='RIGHT_LEFT')"
"ops.matrix_diag_part(x, k, padding_value, align='RIGHT_LEFT')"
"ops.matrix_set_diag(x, diagonal, k=0, align='RIGHT_LEFT')"
"ops.bias_add(input_x, bias)"
"ops.bidense(input1, input2, weight, bias=None)"
"ops.ctc_greedy_decoder(inputs, sequence_length, merge_repeated=True)"
"ops.deformable_conv2d(x, weight, offsets, kernel_size, strides, padding, bias=None, dilations=(1, 1, 1, 1), groups=1, deformable_groups=1, modulated=True)"
"ops.fractional_max_pool3d(input, kernel_size, output_size=None, output_ratio=None, return_indices=False, _random_samples=None)"
"ops.lrn(x, depth_radius=5, bias=1.0, alpha=1.0, beta=0.5, norm_region='ACROSS_CHANNELS')"
ops.fast_gelu(x)
"ops.choice_with_mask(input_x, count=256, seed=None)"
"ops.random_categorical(logits, num_sample, seed=0, dtype=mstype.int64)"
"ops.log_uniform_candidate_sampler(true_classes, num_true=1, num_sampled=5, unique=True, range_max=5, seed=0)"
"ops.uniform_candidate_sampler(true_classes, num_true, num_sampled, unique, range_max, seed=0, remove_accidental_hits=False)"
"ops.bounding_box_decode(anchor_box, deltas, max_shape, means=(0.0, 0.0, 0.0, 0.0), stds=(1.0, 1.0, 1.0, 1.0), wh_ratio_clip=0.016)"
"ops.bounding_box_encode(anchor_box, groundtruth_box, means=(0.0, 0.0, 0.0, 0.0), stds=(1.0, 1.0, 1.0, 1.0))"
"ops.col2im(input_x, output_size, kernel_size, dilation, padding_value, stride)"
"ops.check_valid(bboxes, img_metas)"
"ops.crop_and_resize(image, boxes, box_indices, crop_size, method='bilinear', extrapolation_value=0.0)"
"ops.iou(anchor_boxes, gt_boxes, mode='iou')"
"ops.padding(x, pad_dim_size=8)"
"ops.rotary_position_embedding(x, cos, sin, mode=0)"
"ops.rotated_iou(boxes, query_boxes, trans=False, mode=0, is_cross=True, v_threshold=0.0, e_threshold=0.0)"
"ops.assign(variable, value)"
"ops.assign_add(variable, value)"
"ops.assign_sub(variable, value)"
"ops.scatter_div(input_x, indices, updates)"
"ops.scatter_max(input_x, indices, updates)"
"ops.scatter_min(input_x, indices, updates)"
"ops.scatter_mul(input_x, indices, updates)"
"ops.scatter_nd_add(input_x, indices, updates, use_locking=False)"
"ops.scatter_nd_div(input_x, indices, updates, use_locking=False)"
"ops.scatter_nd_max(input_x, indices, updates, use_locking=False)"
"ops.scatter_nd_min(input_x, indices, updates, use_locking=False)"
"ops.scatter_nd_mul(input_x, indices, updates, use_locking=False)"
"ops.scatter_nd_sub(input_x, indices, updates, use_locking=False)"
"ops.scatter_update(input_x, indices, updates)"
ops.dense_to_sparse_coo(tensor)
ops.dense_to_sparse_csr(tensor)
ops.csr_to_coo(tensor)
ops.coo_abs(x)
ops.coo_acos(x)
ops.coo_acosh(x)
"ops.coo_add(x1, x2, thresh)"
ops.coo_asin(x)
ops.coo_asinh(x)
ops.coo_atan(x)
ops.coo_atanh(x)
ops.coo_ceil(x)
"ops.coo_concat(sp_input, concat_dim=0)"
ops.coo_cos(x)
ops.coo_cosh(x)
ops.coo_exp(x)
ops.coo_expm1(x)
ops.coo_floor(x)
ops.coo_inv(x)
ops.coo_isfinite(x)
ops.coo_isinf(x)
ops.coo_isnan(x)
ops.coo_log(x)
ops.coo_log1p(x)
ops.coo_neg(x)
ops.coo_relu(x)
ops.coo_relu6(x)
ops.coo_round(x)
ops.coo_sigmoid(x)
ops.coo_sin(x)
ops.coo_sinh(x)
ops.coo_softsign(x)
ops.coo_sqrt(x)
ops.coo_square(x)
ops.coo_tan(x)
ops.coo_tanh(x)
ops.csr_abs(x)
ops.csr_acos(x)
ops.csr_acosh(x)
"ops.csr_add(a, b, alpha, beta)"
ops.csr_asin(x)
ops.csr_asinh(x)
ops.csr_atan(x)
ops.csr_atanh(x)
ops.csr_ceil(x)
ops.csr_cos(x)
ops.csr_cosh(x)
ops.csr_exp(x)
ops.csr_expm1(x)
ops.csr_floor(x)
ops.csr_inv(x)
ops.csr_isfinite(x)
ops.csr_isinf(x)
ops.csr_isnan(x)
ops.csr_log(x)
ops.csr_log1p(x)
"ops.csr_mm(a, b, trans_a=False, trans_b=False, adjoint_a=False, adjoint_b=False)"
ops.csr_neg(x)
ops.csr_relu(x)
ops.csr_relu6(x)
ops.csr_round(x)
ops.csr_sigmoid(x)
ops.csr_sin(x)
ops.csr_sinh(x)
"ops.csr_softmax(logits, dtype)"
ops.csr_softsign(x)
ops.csr_sqrt(x)
ops.csr_square(x)
ops.csr_tan(x)
ops.csr_tanh(x)
"nn.EmbeddingLookup(vocab_size, embedding_size, param_init='normal', target='CPU', slice_mode='batch_slice', manual_shapes=None, max_norm=None, sparse=True, dtype=mstype.float32)"
"nn.MultiFieldEmbeddingLookup(vocab_size, embedding_size, field_size, param_init='normal', target='CPU', slice_mode='batch_slice', feature_num_list=None, max_norm=None, sparse=True, operator='SUM', dtype=mstype.float32)"
nn.FastGelu()(x)
"nn.get_activation(name, prim_name=None)"
"nn.LRN(depth_radius=5, bias=1.0, alpha=1.0, beta=0.5, norm_region='ACROSS_CHANNELS')"
"nn.BiDense(in1_channels, in2_channels, out_channels, weight_init=None, bias_init=None, has_bias=True, dtype=mstype.float32)"
"nn.FractionalMaxPool3d(kernel_size, output_size=None, output_ratio=None, return_indices=False, _random_samples=None)(input)"
"nn.Pad(paddings, mode='CONSTANT')(x)"
"nn.DiceLoss(smooth=1e-5)(logits,labels)"
"nn.FocalLoss(weight=None, gamma=2.0, reduction='mean')(logits,labels)"
"nn.MAELoss(reduction='mean')(logits,labels)"
"nn.MultiClassDiceLoss(weights=None, ignore_indiex=None, activation='softmax')"
"nn.RMSELoss()(logits,labels)"
"nn.SampledSoftmaxLoss(num_sampled, num_classes, num_true=1, sampled_values=None, remove_accidental_hits=True, seed=0, reduction='none')(weights, biases, labels, logits)"
"nn.SoftmaxCrossEntropyWithLogits(sparse=False, reduction='none')(logits,labels)"
"nn.AdamWeightDecay(params, learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-6, weight_decay=0.0)(gradients)"
nn.AdaSumByDeltaWeightWrapCell(optimizer)
nn.AdaSumByGradWrapCell(optimizer)
"nn.FTRL(params, initial_accum=0.1, learning_rate=0.001, lr_power=- 0.5, l1=0.0, l2=0.0, use_locking=False, loss_scale=1.0, weight_decay=0.0)(grads)"
"nn.Lamb(params, learning_rate, beta1=0.9, beta2=0.999, eps=1e-6, weight_decay=0.0)(gradients)"
"nn.LARS(optimizer, epsilon=1e-05, coefficient=0.001, use_clip=False, lars_filter=lambda x: ...)(gradients )"
"nn.LazyAdam(params, learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, use_locking=False, use_nesterov=False, weight_decay=0.0, loss_scale=1.0)"
"nn.Momentum(params, learning_rate, momentum, weight_decay=0.0, loss_scale=1.0, use_nesterov=False)"
"nn.OptTFTWrapper(opt, **kwargs)"
"nn.ProximalAdagrad(params, accum=0.1, learning_rate=0.001, l1=0.0, l2=0.0, use_locking=False, loss_scale=1.0, weight_decay=0.0)(grads)"
"nn.ExponentialDecayLR(learning_rate, decay_rate, decay_steps, is_stair=False)(global_step )"
"nn.InverseDecayLR(learning_rate, decay_rate, decay_steps, is_stair=False)(global_step )"
"nn.NaturalExpDecayLR(learning_rate, decay_rate, decay_steps, is_stair=False)(global_step)"
"nn.PolynomialDecayLR(learning_rate, end_learning_rate, decay_steps, power, update_decay_steps=False)(global_step)"
"nn.WarmUpLR(learning_rate, warmup_steps)(global_step)"
"nn.cosine_decay_lr(min_lr, max_lr, total_step, step_per_epoch, decay_epoch)"
"nn.exponential_decay_lr(learning_rate, decay_rate, total_step, step_per_epoch, decay_epoch, is_stair=False)"
"nn.inverse_decay_lr(learning_rate, decay_rate, total_step, step_per_epoch, decay_epoch, is_stair=False)"
"nn.natural_exp_decay_lr(learning_rate, decay_rate, total_step, step_per_epoch, decay_epoch, is_stair=False)"
"nn.piecewise_constant_lr(milestone, learning_rates)"
"nn.polynomial_decay_lr(learning_rate, end_learning_rate, total_step, step_per_epoch, decay_epoch, power, update_decay_epoch=False)"
"nn.warmup_lr(learning_rate, total_step, step_per_epoch, warmup_epoch)"
nn.utils.no_init_parameters()
