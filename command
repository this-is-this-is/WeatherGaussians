cd /home/user/Desktop/RainyGS_tmp

.conda-env/bin/python render_water_ripples.py \
  -s bicycle \
  -m output/bicycle_dsine_fixed \
  --iteration 30000 \
  --view_indices 38 \
  --num_frames 120 \
  --fps 12 \
  --water_npz output/bicycle_dsine_fixed/water/water_gaussians.npz \
  --output_dir output/bicycle_dsine_fixed/test \
  --no_default_ripple \
  --random_ripple_active_count 220 \
  --random_ripple_lifetime 2.0 \
  --ripple_lifetime_fade 0.35 \
  --random_ripple_seed 42 \
  --random_ripple_min_distance 0.50 \
  --random_ripple_amplitude_min 0.007 \
  --random_ripple_amplitude_max 0.018 \
  --random_ripple_wavelength_min 0.16 \
  --random_ripple_wavelength_max 0.28 \
  --random_ripple_speed_min 0.45 \
  --random_ripple_speed_max 0.80 \
  --random_ripple_width_min 0.035 \
  --random_ripple_width_max 0.055 \
  --random_ripple_decay_min 0.45 \
  --random_ripple_decay_max 0.85 \
  --position_strength 0.0 \
  --normal_strength 2.0 \
  --max_displacement 0.04 \
  --radius_noise_strength 0.055 \
  --radius_noise_scale 0.75 \
  --radius_noise_speed 0.60 \
  --micro_ripple_amplitude 0.00025 \
  --micro_ripple_wavelength 0.18 \
  --micro_ripple_speed 0.8 \
  --micro_ripple_octaves 2 \
  --F0 0.40 \
  --k_scale 10.0 \
  --water_tint_strength 0.25 \
  --water_tint_color 0.18 0.48 0.72 \
  --blend_strength 1.0 \
  --occlusion_mode height \
  --occluder_min_height 0.25 \
  --alpha_threshold 0.02 \
  --occlusion_tolerance 0.05 \
  --ssr_steps 64 \
  --ssr_step 0.12 \
  --ssr_tol 0.08


  .conda-env/bin/python render_water_ripples.py \
  --view_indices 38 \
  --camera_motion side_up \
  --camera_motion_side 0.7 \
  --camera_motion_up 0.35


  .conda-env/bin/python render_water_ripples.py \
  --occluder_min_height 0.10