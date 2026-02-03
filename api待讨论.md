<html xmlns:v="urn:schemas-microsoft-com:vml" xmlns:o="urn:schemas-microsoft-com:office:office" xmlns:x="urn:schemas-microsoft-com:office:excel" xmlns="http://www.w3.org/TR/REC-html40">
<head>

<meta name=Generator content="Microsoft Excel">
<!--[if !mso]>
<style>
v\:* {behavior:url(#default#VML);}
o\:* {behavior:url(#default#VML);}
x\:* {behavior:url(#default#VML);}
.shape {behavior:url(#default#VML);}
</style>
<![endif]-->
<style>
<!--.font0
	{color:#000000;
	font-size:11.0pt;
	font-family:宋体;
	font-weight:400;
	font-style:normal;
	text-decoration:none;}
.font1
	{color:#000000;
	font-size:12.0pt;
	font-family:宋体;
	font-weight:400;
	font-style:normal;
	text-decoration:none;}
.font2
	{color:#000000;
	font-size:12.0pt;
	font-family:宋体;
	font-weight:400;
	font-style:normal;
	text-decoration:none;}
.font3
	{color:#000000;
	font-size:12.0pt;
	font-family:宋体;
	font-weight:400;
	font-style:italic;
	text-decoration:none;}
br
	{mso-data-placement:same-cell;}
td
	{padding-top:1px;
	padding-left:1px;
	padding-right:1px;
	mso-ignore:padding;
	color:#000000;
	font-size:11.0pt;
	font-weight:400;
	font-style:normal;
	text-decoration:none;
	font-family:宋体;
	mso-generic-font-family:auto;
	mso-font-charset:134;
	mso-number-format:General;
	border:none;
	mso-background-source:auto;
	mso-pattern:auto;
	text-align:general;
	vertical-align:middle;
	white-space:nowrap;
	mso-rotate:0;
	mso-protection:locked visible;}
.et2
	{font-size:12.0pt;
	mso-generic-font-family:auto;
	mso-font-charset:134;
	white-space:normal;}
.et3
	{font-size:12.0pt;
	mso-generic-font-family:auto;
	mso-font-charset:134;
	white-space:normal;}
-->
</style>
</head>
<body>
<!--StartFragment-->

ops.multinomial_with_replacement(x, seed, offset, numsamples, replacement=False)
--
ops.gather_nd(input_x, indices)
ops.inplace_add(x, v, indices)
ops.inplace_index_add(var, indices, updates, axis)
ops.inplace_sub(x, v, indices)
ops.inplace_update(x, v, indices)
ops.population_count(input_x)
ops.reverse_sequence(x, seq_lengths, seq_dim, batch_dim=0)
ops.scatter_nd(indices, updates, shape)
ops.sequence_mask(lengths, maxlen=None)
ops.shuffle(x, seed=None)
ops.slice(input_x, begin, size)
ops.slice_scatter(input, src, axis=0, start=None, end=None, step=1)
ops.strided_slice(input_x, begin, end, strides, begin_mask=0, end_mask=0, ellipsis_mask=0, new_axis_mask=0, shrink_axis_mask=0)
ops.tensor_scatter_add(input_x, indices, updates)
ops.tensor_scatter_div(input_x, indices, updates)
ops.tensor_scatter_max(input_x, indices, updates)
ops.tensor_scatter_min(input_x, indices, updates)
ops.tensor_scatter_mul(input_x, indices, updates)
ops.tensor_scatter_sub(input_x, indices, updates)
ops.tensor_scatter_elements(input_x, indices, updates, axis=0, reduction='none')
ops.unsorted_segment_max(x, segment_ids, num_segments)
ops.unsorted_segment_min(x, segment_ids, num_segments)
ops.unsorted_segment_prod(x, segment_ids, num_segments)
ops.unsorted_segment_sum(input_x, segment_ids, num_segments)
ops.cast(input, dtype)
ops.clip_by_global_norm(x, clip_norm=1.0, use_norm=None)
ops.clip_by_norm(x, max_norm, norm_type=2.0, error_if_nonfinite=False)
ops.bessel_k0(x)
ops.bessel_k0e(x)
ops.bessel_k1(x)
ops.bessel_k1e(x)
ops.xdivy(x, y)
ops.intopk(x1, x2, k)
ops.matrix_band_part(x, lower, upper)
ops.matrix_solve(matrix, rhs, adjoint=False)
ops.matrix_diag(x, k=0, num_rows=- 1, num_cols=- 1, padding_value=0, align='RIGHT_LEFT')
ops.matrix_diag_part(x, k, padding_value, align='RIGHT_LEFT')
ops.matrix_set_diag(x, diagonal, k=0, align='RIGHT_LEFT')
ops.bidense(input1, input2, weight, bias=None)
ops.ctc_greedy_decoder(inputs, sequence_length, merge_repeated=True)
ops.deformable_conv2d(x, weight, offsets, kernel_size, strides, padding, bias=None, dilations=(1, 1, 1, 1), groups=1, deformable_groups=1, modulated=True)
ops.fractional_max_pool3d(input, kernel_size, output_size=None, output_ratio=None, return_indices=False, _random_samples=None)
ops.fast_gelu(x)
ops.swiglu(input, dim=- 1)
ops.choice_with_mask(input_x, count=256, seed=None)
ops.random_categorical(logits, num_sample, seed=0, dtype=mstype.int64)
ops.log_uniform_candidate_sampler(true_classes, num_true=1, num_sampled=5, unique=True, range_max=5, seed=0)
ops.uniform_candidate_sampler(true_classes, num_true, num_sampled, unique, range_max, seed=0, remove_accidental_hits=False)
ops.bounding_box_decode(anchor_box, deltas, max_shape, means=(0.0, 0.0, 0.0, 0.0), stds=(1.0, 1.0, 1.0, 1.0), wh_ratio_clip=0.016)
ops.bounding_box_encode(anchor_box, groundtruth_box, means=(0.0, 0.0, 0.0, 0.0), stds=(1.0, 1.0, 1.0, 1.0))
ops.check_valid(bboxes, img_metas)
ops.crop_and_resize(image, boxes, box_indices, crop_size, method='bilinear', extrapolation_value=0.0)
ops.iou(anchor_boxes, gt_boxes, mode='iou')
ops.rotary_position_embedding(x, cos, sin, mode=0)
ops.rotated_iou(boxes, query_boxes, trans=False, mode=0, is_cross=True, v_threshold=0.0, e_threshold=0.0)
ops.scatter_div(input_x, indices, updates)
ops.scatter_max(input_x, indices, updates)
ops.scatter_min(input_x, indices, updates)
ops.scatter_mul(input_x, indices, updates)
ops.scatter_nd_add(input_x, indices, updates, use_locking=False)
ops.scatter_nd_div(input_x, indices, updates, use_locking=False）
ops.scatter_nd_max(input_x, indices, updates, use_locking=False)
ops.scatter_nd_min(input_x, indices, updates, use_locking=False)
ops.scatter_nd_mul(input_x, indices, updates, use_locking=False)
ops.scatter_nd_sub(input_x, indices, updates, use_locking=False)
ops.scatter_update(input_x, indices, updates)
nn.RNN(input_size, hidden_size, num_layers=1, nonlinearity='tanh', has_bias=True, batch_first=False, dropout=0.0, bidirectional=False,dtype=None)x,hx,seq_length)
nn.GRU(input_size, hidden_size, num_layers=1, has_bias=True, batch_first=False, dropout=0.0, bidirectional=False, dtype=None)(x,hx,seq_length)
nn.LSTM(input_size, hidden_size, num_layers=1, bias=True, batch_first=False, dropout=0.0, bidirectional=False, proj_size=0, device=None, dtype=None)(x,hx,seq_length)
nn.EmbeddingLookup(vocab_size, embedding_size, param_init='normal', target='CPU', slice_mode='batch_slice', manual_shapes=None, max_norm=None, sparse=True, dtype=mstype.float32)
nn.MultiFieldEmbeddingLookup(vocab_size, embedding_size, field_size, param_init='normal', target='CPU', slice_mode='batch_slice', feature_num_list=None, max_norm=None, sparse=True, operator='SUM', dtype=mstype.float32)
nn.FastGelu()(x)
nn.get_activation(name, prim_name=None)
nn.BiDense(in1_channels, in2_channels, out_channels, weight_init=None, bias_init=None, has_bias=True, dtype=mstype.float32)
nn.FractionalMaxPool3d(kernel_size, output_size=None, output_ratio=None, return_indices=False, _random_samples=None)(input）
nn.RMSELoss()(logits,labels）
nn.SampledSoftmaxLoss(num_sampled, num_classes, num_true=1, sampled_values=None, remove_accidental_hits=True, seed=0, reduction='none')(weights, biases, labels, logits）
nn.SoftmaxCrossEntropyWithLogits(sparse=False, reduction='none')(logits,labels)
nn.AdamWeightDecay(params, learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-6, weight_decay=0.0)(gradients)
nn.AdaSumByDeltaWeightWrapCell(optimizer)
nn.AdaSumByGradWrapCell(optimizer)
nn.FTRL(params, initial_accum=0.1, learning_rate=0.001, lr_power=- 0.5, l1=0.0, l2=0.0, use_locking=False, loss_scale=1.0, weight_decay=0.0)(grads)
nn.Lamb(params, learning_rate, beta1=0.9, beta2=0.999, eps=1e-6, weight_decay=0.0)（gradients)
nn.LARS(optimizer, epsilon=1e-05, coefficient=0.001, use_clip=False, lars_filter=lambda x: ...)(gradients )
nn.Momentum(params, learning_rate, momentum, weight_decay=0.0, loss_scale=1.0, use_nesterov=False)
nn.OptTFTWrapper(opt, **kwargs)
nn.ProximalAdagrad(params, accum=0.1, learning_rate=0.001, l1=0.0, l2=0.0, use_locking=False, loss_scale=1.0, weight_decay=0.0)(grads）
nn.CosineDecayLR(min_lr, max_lr, decay_steps)(global_step )
nn.ExponentialDecayLR(learning_rate, decay_rate, decay_steps, is_stair=False)(global_step )
nn.InverseDecayLR(learning_rate, decay_rate, decay_steps, is_stair=False)(global_step )
nn.NaturalExpDecayLR(learning_rate, decay_rate, decay_steps, is_stair=False)(global_step)
nn.PolynomialDecayLR(learning_rate, end_learning_rate, decay_steps, power, update_decay_steps=False)(global_step)
nn.WarmUpLR(learning_rate, warmup_steps)(global_step)
nn.cosine_decay_lr(min_lr, max_lr, total_step, step_per_epoch, decay_epoch)
nn.exponential_decay_lr(learning_rate, decay_rate, total_step, step_per_epoch, decay_epoch, is_stair=False)
nn.inverse_decay_lr(learning_rate, decay_rate, total_step, step_per_epoch, decay_epoch, is_stair=False)
nn.natural_exp_decay_lr(learning_rate, decay_rate, total_step, step_per_epoch, decay_epoch, is_stair=False)
nn.piecewise_constant_lr(milestone, learning_rates)
nn.polynomial_decay_lr(learning_rate, end_learning_rate, total_step, step_per_epoch, decay_epoch, power, update_decay_epoch=False)
nn.warmup_lr(learning_rate, total_step, step_per_epoch, warmup_epoch)


<!--EndFragment-->
</body>

</html>
