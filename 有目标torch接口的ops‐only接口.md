"ops.heaviside(input, values)",torch.heaviside
"ops.logspace(start, end, steps, base=10, *, dtype=mstype.float32)",torch.logspace
"ops.range(start, end, step, maxlen=1000000)","torch.range(start=0, end, step=1, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False)"
"ops.gamma(shape, alpha, beta, seed=None)",torch.distribution.gamma.Gamma
"ops.laplace(shape, mean, lambda_param, seed=None)",torch.distribution.laplace.Laplace
"ops.random_gamma(shape, alpha, seed=None)",torch.distribution.gamma.Gamma
"ops.random_poisson(shape, rate, seed=None, dtype=mstype.float32)",torch.poisson
"ops.standard_laplace(shape, seed=None)",torch.distribution.laplace.Laplace
"ops.uniform(shape, minval, maxval, seed=None, dtype=mstype.float32)",torch.distribution.uniform.Uniform
ops.argwhere(input),torch.argwhere
ops.block_diag(*inputs),torch.block_diag
"ops.channel_shuffle(x, groups)",torch.nn.modules.ChannelShuffle
ops.column_stack(tensors),torch.column_stack
ops.conj(input),torch.conj
"ops.diagflat(input, offset=0)",torch.diagflat
"ops.diagonal(input, offset=0, dim1=0, dim2=1)",torch.diagonal
"ops.diagonal_scatter(input, src, offset=0, dim1=0, dim2=1)",torch.diagonal_scatter
"ops.diag_embed(input, offset=0, dim1=-2, dim2=-1)",torch.diag_embed
"ops.dsplit(input, indices_or_sections)",torch.dsplit
ops.dstack(tensors),torch.dstack
ops.fliplr(input),torch.fliplr
ops.flipud(input),torch.flipud
"ops.gather_d(x, dim, index)",torch.gather
"ops.gather_elements(input, dim, index)",torch.gather
"ops.hsplit(input, indices_or_sections)",torch.hsplit
ops.hstack(tensors),torch.hstack
ops.is_nonzero(input),torch.is_nonzero
"ops.moveaxis(x, source, destination)","torch.moveaxis(input, source, destination)"
"ops.movedim(x, source, destination)","torch.movedim(input, source, destination)"
"ops.nanmean(input, axis=None, keepdims=False, *, dtype=None)","torch.nanmean(input, dim=None, keepdim=False, *, dtype=None, out=None)"
"ops.nanmedian(input, axis=- 1, keepdims=False)","torch.nanmedian(input, dim=None, keepdim=False, *, out=None)"
ops.numel(input),torch.numel
ops.row_stack(tensors),torch.row_stack
ops.vstack(inputs),"torch.vstack(tensors, *, out=None)"
"ops.select_scatter(input, src, axis, index)","torch.select_scatter(input, src, dim, index)"
"ops.swapdims(input, dim0, dim1)",torch.swapdims
"ops.tensor_split(input, indices_or_sections, axis=0)",torch.tensor_split
ops.view_as_real(input),torch.view_as_real
"ops.vsplit(input, indices_or_sections)",torch.vsplit
ops.vstack(inputs),"torch.vstack(tensors, *, out=None)"
"ops.renorm(input, p, axis, maxnorm)","torch.renorm(input, p, dim, maxnorm, *, out=None)"
ops.absolute(input),torch.absolute
"ops.addcdiv(input, tensor1, tensor2, value=1)","torch.addcdiv(input, tensor1, tensor2, *, value=1, out=None)"
"ops.addcmul(input, tensor1, tensor2, value=1)","torch.addcmul(input, tensor1, tensor2, *, value=1, out=None)"
ops.angle(input),torch.angle
ops.atleast_1d(inputs),torch.atleast_1d(*tensors)
ops.atleast_2d(inputs),torch.atleast_2d(*tensors)
ops.atleast_3d(inputs),torch.atleast_3d(*tensors)
ops.i0(input),torch.i0
ops.bessel_i0(x),torch.special.i0
ops.bessel_i0e(x),torch.special.i0
ops.bessel_i1(x),torch.special.i1
ops.bessel_i1e(x),torch.special.i1e
ops.bessel_j0(x),torch.special.bessel_j0
ops.bessel_j1(x),torch.special.bessel_j1
ops.bessel_y0(x),torch.special.bessel_y0
ops.bessel_y1(x),torch.special.bessel_y1
"ops.bitwise_left_shift(input, other)",torch.bitwise_left_shift
"ops.bitwise_right_shift(input, other)",torch.bitwise_right_shift
"ops.clip(input, min=None, max=None)",torch.clip
"ops.combinations(input, r=2, with_replacement=False)",torch.combinations
"ops.copysign(x, other)",torch.copysign
"ops.cosine_similarity(x1, x2, dim=1, eps=1e-08)",torch.nn.functional.cosine_similarity
"ops.cov(input, *, correction=1, fweights=None, aweights=None)",torch.cov
ops.deg2rad(x),torch.deg2rad
ops.digamma(input),torch.digamma
"ops.fmax(input, other)",torch.fmax
"ops.gcd(input, other)",torch.gcd
"ops.hypot(input, other)",torch.hypot
"ops.igamma(input, other)",torch.igamma
"ops.igammac(input, other)",torch.igammac
"ops.lcm(input, other)",torch.lcm
"ops.ldexp(x, other)",torch.ldexp
"ops.logit(input, eps=None)",torch.logit
"ops.multiply(input, other)",torch.multiply
"ops.mvlgamma(input, p)",torch.mvlgamma
"ops.nextafter(input, other)",torch.nextafter
"ops.polygamma(n, input)",torch.polygamma
ops.positive(input),torch.positive
ops.rad2deg(x),torch.rad2deg
"ops.rot90(input, k, dims)","torch.rot90(input, k=1, dims=(0, 1))"
ops.sgn(input),torch.sgn
ops.signbit(input),torch.signbit
"ops.subtract(input, other, *, alpha=1)",torch.substract
ops.tanhshrink(input),torch.tanhshrink
"ops.trapz(y, x=None, *, dx=1.0, dim=-1)","torch.trapezoid(y, x=None, *, dx=None, dim=-1)"
"ops.tril_indices(row, col, offset=0, *, dtype=mstype.int64)",torch.tril_indices
"ops.triu_indices(row, col, offset=0, *, dtype=mstype.int64)",torch.triu_indices
"ops.true_divide(dividend, divisor)",torch.true_divide
"ops.truncate_mod(x, y)","torch.fmod(input, other, *, out=None)"
"ops.zeta(input, other)",torch.special.zeta
"ops.aminmax(input, *, axis=0, keepdims=False)","torch.aminmax(input, *, dim=None, keepdim=False, out=None)"
"ops.logcumsumexp(input, axis)","torch.logcumsumexp(input, dim, *, out=None)"
"ops.bucketize(input, boundaries, *, right=False)",torch.bucketize
"ops.ge(input, other)",torch.ge
ops.isnan(input),torch.isnan
ops.isposinf(input),torch.isposinf
ops.isreal(input),torch.isreal
ops.is_complex(input),torch.is_complex
ops.is_floating_point(input),torch.is_floating_point
ops.msort(input),torch.msort
"ops.addr(x, vec1, vec2, *, beta=1, alpha=1)","torch.addr(input, vec1, vec2, *, beta=1, alpha=1, out=None)"
ops.adjoint(x),torch.adjoint(input)
"ops.cholesky(input_x, upper=False)","torch.cholesky(input, upper=False, *, out=None)"
"ops.cholesky_solve(input, input2, upper=False)",torch.cholesky_solve
"ops.cond(A, p=None)","torch.cond(pred, true_fn, false_fn, operands=())"
ops.eigvals(A),torch.linalg.eigvals
ops.geqrf(input),torch.geqrf
"ops.ger(input, vec2)",torch.ger
"ops.inner(input, other)",torch.inner
"ops.kron(input, other)",torch.kron
ops.logdet(input),torch.logdet
"ops.lu_solve(b, LU_data, LU_pivots)",torch.lu_solve
"ops.lu_unpack(LU_data, LU_pivots, unpack_data=True, unpack_pivots=True)",torch.lu_unpack
"ops.orgqr(input, input2)",torch.orgqr
"ops.ormqr(input, tau, other, left=True, transpose=False)",torch.ormqr
"ops.pinv(x, *, atol=None, rtol=None, hermitian=False)",torch.linalg.pinv
"ops.svd(input, full_matrices=False, compute_uv=True)","torch.svd(input, some=True, compute_uv=True, *, out=None)"
ops.slogdet(input),torch.slogdet(input)
"ops.tensor_dot(x1, x2, axes)","torch.tensordot(a, b, dims=2, out=None)"
"ops.vander(x, N=None)","torch.vander(x, N=None, increasing=False)"
"ops.vecdot(x, y, *, axis=- 1)","torch.linalg.vecdot(x, y, *, dim=-1, out=None)"
"ops.bartlett_window(window_length, periodic=True, *, dtype=None)",torch.bartlett_window
"ops.blackman_window(window_length, periodic=True, *, dtype=None)",torch.blackman_window
"ops.hamming_window(window_length, periodic=True, alpha=0.54, beta=0.46, *, dtype=None)",torch.hamming_window
"ops.hann_window(window_length, periodic=True, *, dtype=None)",torch.hann_window
"ops.kaiser_window(window_length, periodic=True, beta=12.0, *, dtype=None)",torch.kaiser_window
"ops.dropout1d(input, p=0.5, training=True)",torch.nn.functional.dropout1d
"ops.dropout2d(input, p=0.5, training=True)",torch.nn.functional.dropout2d
"ops.dropout2d(input, p=0.6, training=True)",torch.nn.functional.dropout3d
"ops.lp_pool1d(x, norm_type, kernel_size, stride=None, ceil_mode=False)",torch.nn.functional.lp_pool1d
"ops.lp_pool2d(x, norm_type, kernel_size, stride=None, ceil_mode=False)",torch.nn.functional.lp_pool2d
"ops.max_pool3d(x, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)",torch.nn.functional.max_pool3d
"ops.max_unpool1d(x, indices, kernel_size, stride=None, padding=0, output_size=None)",torch.nn.functional.max_unpool1d
"ops.max_unpool3d(x, indices, kernel_size, stride=None, padding=0, output_size=None)",torch.nn.functional.max_unpool3d
"ops.rms_norm(x, gamma, epsilon=1e-6)",torch.nn.functional.rms_norm
"ops.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0, reduction='mean', zero_infinity=False)",torch.nn.functional.ctc_loss
"ops.gaussian_nll_loss(x, target, var, full=False, eps=1e-6, reduction='mean')",torch.nn.functional.gaussian_nll_loss
"ops.hinge_embedding_loss(inputs, targets, margin=1.0, reduction='mean')","torch.nn.functional.hinge_embedding_loss(input, target, margin=1.0, size_average=None, reduce=None, reduction='mean')"
"ops.huber_loss(input, target, reduction='mean', delta=1.0)",torch.nn.functional.huber_loss
"ops.margin_ranking_loss(input1, input2, target, margin=0.0, reduction='mean')",torch.nn.functional.margin_ranking_loss
"ops.multi_margin_loss(input, target, p=1, margin=1, weight=None, reduction='mean')",torch.nn.functional.multi_margin_loss
"ops.multilabel_margin_loss(input, target, reduction='mean')",torch.nn.functional.multilabel_margin_loss
"ops.multilabel_soft_margin_loss(input, target, weight=None, reduction='mean')",torch.nn.functional.multilabel_soft_margin_loss
"ops.soft_margin_loss(input, target, reduction='mean')",torch.nn.functional.soft_margin_loss
"ops.triplet_margin_loss(anchor, positive, negative, margin=1.0, p=2, eps=1e-06, swap=False, reduction='mean')",torch.nn.functional.triplet_margin_loss
"ops.celu(x, alpha=1.0)",torch.nn.functional.celu
"ops.gumbel_softmax(logits, tau=1.0, hard=False, dim=- 1)",torch.nn.functional.gumbel_softmax
"ops.hardtanh(input, min_val=- 1.0, max_val=1.0)","torch.nn.functional.hardtanh(input, min_val=-1., max_val=1., inplace=False)"
"ops.rrelu(input, lower=1.0/8, upper=1.0/3)",torch.nn.functional.rrelu
"ops.softmin(x, axis=- 1, *, dtype=None)",torch.nn.functional.softmin
ops.softsign(x),torch.nn.functional.softsign
"ops.dist(input, other, p=2)",torch.dist
"ops.pdist(input, p=2.0)",torch.pdist
"ops.affine_grid(theta, size, align_corners=False)",torch.nn.functional.affine_grid
"ops.pixel_unshuffle(input, downscale_factor)",torch.nn.functional.pixel_unshuffle
"ops.upsample(input, size=None, scale_factor=None, mode='nearest', align_corners=None, recompute_scale_factor=None)",torch.nn.functional.upsample
"nn.Conv1dTranspose(in_channels, out_channels, kernel_size, stride=1, pad_mode='same', padding=0, dilation=1, group=1, has_bias=False, weight_init=None, bias_init=None, dtype=mstype.float32)(x)","torch.nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1, bias=True, dilation=1, padding_mode='zeros', device=None, dtype=None)(input）"
"nn.Conv3dTranspose(in_channels, out_channels, kernel_size, stride=1, pad_mode='same', padding=0, dilation=1, group=1, output_padding=0, has_bias=False, weight_init=None, bias_init=None, data_format='NCDHW', dtype=mstype.float32)","torch.nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1, bias=True, dilation=1, padding_mode='zeros', device=None, dtype=None)(input）"
"nn.RNN(input_size, hidden_size, num_layers=1, nonlinearity='tanh', has_bias=True, batch_first=False, dropout=0.0, bidirectional=False,dtype=None)(x,hx,seq_length)","torch.nn.RNN(input_size, hidden_size, num_layers=1, nonlinearity='tanh', bias=True, batch_first=False, dropout=0.0, bidirectional=False, device=None, dtype=None)(input,hx)"
"nn.RNNCell(input_size, hidden_size, has_bias=True, nonlinearity='tanh', dtype=mstype.float32)","torch.nn.RNNCell(input_size, hidden_size, bias=True, nonlinearity='tanh', device=None, dtype=None)"
"nn.GRU(input_size, hidden_size, num_layers=1, has_bias=True, batch_first=False, dropout=0.0, bidirectional=False, dtype=None)(x,hx,seq_length)","torch.nn.GRU(input_size, hidden_size, num_layers=1, bias=True, batch_first=False, dropout=0.0, bidirectional=False, device=None, dtype=None)(input,h_0)"
"nn.GRUCell(input_size, hidden_size, has_bias=True, dtype=mstype.float32)(x,hx)","torch.nn.GRUCell(input_size, hidden_size, bias=True, device=None, dtype=None)(input ,hidden)"
"nn.LSTM(input_size, hidden_size, num_layers=1, bias=True, batch_first=False, dropout=0.0, bidirectional=False, proj_size=0, device=None, dtype=None)(x,hx,seq_length)","torch.nn.LSTM(input_size, hidden_size, num_layers=1, bias=True, batch_first=False, dropout=0.0, bidirectional=False, proj_size=0, device=None, dtype=None)(input,h_0,c_0)"
"nn.LSTMCell(input_size, hidden_size, has_bias=True, dtype=mstype.float32)","torch.nn.LSTMCell(input_size, hidden_size, bias=True, device=None, dtype=None)"
"nn.MultiheadAttention(embed_dim, num_heads, dropout=0.0, has_bias=True, add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None, batch_first=False, dtype=mstype.float32)","torch.nn.MultiheadAttention(embed_dim, num_heads, dropout=0.0, bias=True, add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None, batch_first=False, device=None, dtype=None)"
"nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=2048, dropout=0.1, activation='relu', layer_norm_eps=1e-5, batch_first=False, norm_first=False, dtype=mstype.float32)","torch.nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=2048, dropout=0.1, activation=<function relu>, layer_norm_eps=1e-05, batch_first=False, norm_first=False, bias=True, device=None, dtype=None)"
"nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward=2048, dropout=0.1, activation='relu', layer_norm_eps=1e-5, batch_first=False, norm_first=False, dtype=mstype.float32)","torch.nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward=2048, dropout=0.1, activation=<function relu>, layer_norm_eps=1e-05, batch_first=False, norm_first=False, bias=True, device=None, dtype=None)
"
"nn.TransformerEncoder(encoder_layer, num_layers, norm=None)","torch.nn.TransformerEncoder(encoder_layer, num_layers, norm=None, enable_nested_tensor=True, mask_check=True)[source]"
"nn.TransformerDecoder(decoder_layer, num_layers, norm=None)","torch.nn.TransformerDecoder(decoder_layer, num_layers, norm=None)"
"nn.Transformer(d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048, dropout=0.1, activation='relu', custom_encoder=None, custom_decoder=None, layer_norm_eps=1e-5, batch_first=False, norm_first=False, dtype=mstype.float32)","torch.nn.Transformer(d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048, dropout=0.1, activation=<function relu>, custom_encoder=None, custom_decoder=None, layer_norm_eps=1e-05, batch_first=False, norm_first=False, bias=True, device=None, dtype=None)"
nn.CELU(alpha=1.0)(x),"torch.nn.CELU(alpha=1.0, inplace=False)(input)"
"nn.Hardtanh(min_val=- 1.0, max_val=1.0)(x)","torch.nn.HardTanh(min_val -1.0,
max_val=1.0,inplace=False)(input)"
nn.LeakyReLU(alpha=0.2)(x),"torch.nn.LeakyReLU(negative_slope=1e-2, inplace=False)(input)"
nn.Softsign()(x),torch.nn.Softsing()(input)
"nn.RReLU(lower=1/8, upper=1/3)(x)",torch.nn.RReLU
nn.Softmin(axis=-1)(x),torch.nn.Softmin(dim=None)(input)
nn.Softmax2d()(x),torch.nn.Softmax2d()(input)
nn.Tanhshrink()(x),torch.nn.Tanhshrink()(input)
nn.Dropout1d(p=0.5)(x),"torch.nn.Dropout1d)(p=0.5,inplace=False)(input)"
nn.Dropout2d(p=0.5)(x),"torch.nn.Dropout2d)(p=0.5,inplace=False)(input)"
nn.Dropout3d(p=0.5)(x),"torch.nn.Dropout3d)(p=0.5,inplace=False)(input)"
"nn.InstanceNorm1d(num_features, eps=1e-5, momentum=0.1, affine=True, gamma_init='ones', beta_init='zeros', dtype=mstype.float32)(x)","torch.nn.InstanceNorm1d(num_features, eps=1e-05, momentum=0.1, affine=False, track_running_stats=False, device=None, dtype=None)(input)"
"nn.InstanceNorm2d(num_features, eps=1e-5, momentum=0.1, affine=True, gamma_init='ones', beta_init='zeros', dtype=mstype.float32)(x)","torch.nn.InstanceNorm2d(num_features, eps=1e-05, momentum=0.1, affine=False, track_running_stats=False, device=None, dtype=None)(input)"
"nn.InstanceNorm3d(num_features, eps=1e-5, momentum=0.1, affine=True, gamma_init='ones', beta_init='zeros', dtype=mstype.float32)(x)","torch.nn.InstanceNorm3d(num_features, eps=1e-05, momentum=0.1, affine=False, track_running_stats=False, device=None, dtype=None)(input)"
"nn.AdaptiveMaxPool3d(output_size, return_indices=False)(input)","torch.nn.AdaptiveMaxPool3d(output_size, return_indices=False)(input)"
"nn.AvgPool1d(kernel_size=1, stride=1, pad_mode='valid', padding=0, ceil_mode=False, count_include_pad=True)(x)","torch.nn.AvgPool1d(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True)(input)"
"nn.LPPool1d(norm_type, kernel_size, stride=None, ceil_mode=False)(x)","torch.nn.LPPool1d(norm_type, kernel_size, stride=None, ceil_mode=False)(input)"
"nn.LPPool2d(norm_type, kernel_size, stride=None, ceil_mode=False)(x)","torch.nn.LPPool2d(norm_type, kernel_size, stride=None, ceil_mode=False)(input)"
"nn.MaxPool1d(kernel_size=1, stride=1, pad_mode='valid', padding=0, dilation=1, return_indices=False, ceil_mode=False)(x)","torch.nn.MaxPool1d(kernel_size, stride=None, padding=0, dilation=1, return_indices=False, ceil_mode=False)(input)"
"nn.MaxPool2d(kernel_size=1, stride=1, pad_mode='valid', padding=0, dilation=1, return_indices=False, ceil_mode=False, data_format='NCHW')(x)","torch.nn.MaxPool2d(kernel_size, stride=None, padding=0, dilation=1, return_indices=False, ceil_mode=False)(input)"
"nn.MaxPool3d(kernel_size=1, stride=1, pad_mode='valid', padding=0, dilation=1, return_indices=False, ceil_mode=False)(x)","torch.nn.MaxPool3d(kernel_size, stride=None, padding=0, dilation=1, return_indices=False, ceil_mode=False)(input)"
"nn.MaxUnpool1d(kernel_size, stride=None, padding=0)(x, indices,output_size)","torch.nn.MaxUnpool1d(kernel_size, stride=None, padding=0)(input,indices,output_size)"
"nn.MaxUnpool3d(kernel_size, stride=None, padding=0)(x, indices,output_size)","torch.nn.MaxUnpool3d(kernel_size, stride=None, padding=0)(input,indices,output_size)"
nn.PixelUnshuffle(downscale_factor)(input),torch.nn.PixelUnshuffle(downscale_factor))(input)
nn.ChannelShuffle(groups)(x),torch.nn.ChannelShuffle(groups)(input)
"nn.Flatten(start_dim=1, end_dim=-1)(x)","torch.nn.modules.flatten.Flatten(start_dim=1, end_dim=-1)(input)"
"nn.Unflatten(axis, unflattened_size)(input)","torch.nn.modules.flatten.Unflatten(dim, unflattened_size)(input)"
"nn.CTCLoss(blank=0, reduction='mean', zero_infinity=False)
(log_probs,targets,input_lengths,target_lengths)","torch.nn.CTCLoss(blank=0, reduction='mean', zero_infinity=False)(log_probs,targets,input_lengths,target_lengths)"
"nn.GaussianNLLLoss(*, full=False, eps=1e-6, reduction='mean')(logits,labels,var)","torch.nn.GaussianNLLLoss(*, full=False, eps=1e-06, reduction='mean')(input,target,var)"
"nn.HingeEmbeddingLoss(margin=1.0, reduction='mean')(logits,labels)","torch.nn.HingeEmbeddingLoss(margin=1.0, size_average=None, reduce=None, reduction='mean')(input,target)"
"nn.HuberLoss(reduction='mean', delta=1.0)(logits,labels)","torch.nn.HuberLoss(reduction='mean', delta=1.0)(input,target)"
"nn.MarginRankingLoss(margin=0.0, reduction='mean')(input1,input2,target)","torch.nn.MarginRankingLoss(margin=0.0, size_average=None, reduce=None, reduction='mean')(input1,input2,target)"
"nn.MultilabelMarginLoss(reduction='mean')(x,target)","torch.nn.MultiLabelMarginLoss(size_average=None, reduce=None, reduction='mean')(input,target)"
"nn.MultiLabelSoftMarginLoss(weight=None, reduction='mean')(x,target)","torch.nn.MultiLabelSoftMarginLoss(weight=None, size_average=None, reduce=None, reduction='mean')(input,target)"
"nn.MultiMarginLoss(p=1, margin=1.0, reduction='mean', weight=None)(x,target)","torch.nn.MultiMarginLoss(p=1, margin=1.0, weight=None, size_average=None, reduce=None, reduction='mean')(input,target)"
"nn.PoissonNLLLoss(log_input=True, full=False, eps=1e-08, reduction='mean')(input,target)","torch.nn.PoissonNLLLoss(log_input=True, full=False, size_average=None, eps=1e-08, reduce=None, reduction='mean')(input,target)"
"nn.SoftMarginLoss(reduction='mean')(logits,labels)","torch.nn.SoftMarginLoss(size_average=None, reduce=None, reduction='mean')(input, target)"
"nn.TripletMarginLoss(p=2, swap=False, eps=1e-06, reduction='mean', margin=1.)(x, positive, negative, margin=1.)","torch.nn.TripletMarginLoss(margin=1.0, p=2.0, eps=1e-06, swap=False, size_average=None, reduce=None, reduction='mean')(anchor, positive, negative)"
"nn.Adadelta(params, learning_rate=1.0, rho=0.9, epsilon=1e-6, loss_scale=1.0, weight_decay=0.0)(grads)","torch.optim.adadelta.Adadelta(params, lr=1.0, rho=0.9, eps=1e-06, weight_decay=0, foreach=None, *, capturable=False, maximize=False, differentiable=False)"
"nn.Adagrad(params, accum=0.1, learning_rate=0.001, update_slots=True, loss_scale=1.0, weight_decay=0.0)(grads)","torch.optim.adagrad.Adagrad(params, lr=0.01, lr_decay=0, weight_decay=0, initial_accumulator_value=0, eps=1e-10, foreach=None, *, maximize=False, differentiable=False, fused=None)"
"nn.AdaMax(params, learning_rate=0.001, beta1=0.9, beta2=0.999, eps=1e-08, weight_decay=0.0, loss_scale=1.0)(gradients)","torch.optim.Adamax(params, lr=0.002, betas=(0.9, 0.999), eps=1e-08, weight_decay=0, foreach=None, *, maximize=False, differentiable=False)"
"nn.ASGD(params, learning_rate=0.1, lambd=1e-4, alpha=0.75, t0=1e6, weight_decay=0.0)(gradients )","torch.optim.ASGD(params, lr=0.01, lambd=0.0001, alpha=0.75, t0=1000000.0, weight_decay=0, foreach=None, maximize=False, differentiable=False, capturable=False)"
"nn.RMSProp(params, learning_rate=0.1, decay=0.9, momentum=0.0, epsilon=1e-10, use_locking=False, centered=False, loss_scale=1.0, weight_decay=0.0)(gradients)","torch.optim.RMSprop(params, lr=0.01, alpha=0.99, eps=1e-08, weight_decay=0, momentum=0, centered=False, capturable=False, foreach=None, maximize=False, differentiable=False)"
"nn.Rprop(params, learning_rate=0.1, etas=(0.5, 1.2), step_sizes=(1e-6, 50.), weight_decay=0.)(gradients)","torch.optim.Rprop(params, lr=0.01, etas=(0.5, 1.2), step_sizes=(1e-06, 50), *, capturable=False, foreach=None, maximize=False, differentiable=False)"
"nn.CosineDecayLR(min_lr, max_lr, decay_steps)(global_step )","torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0, T_mult=1, eta_min=0.0, last_epoch=-1)"
