% =========================================================================
% SCRIPT: Proposed Deep Autoencoder Including Aggregation of Input Runs
% =========================================================================
%
% Main script for ME thesis
%
% Written by Cian Ó Cathasaigh + Gemini Pro
% =========================================================================
clear;
clc;
close all;
opengl software;

%% ---------------------- USER INPUTS ---------------------------------
% --- Data Files & States ---
data_folder = pwd;
healthy_base_prefix = 'A';
damage_state_prefixes = {'A', 'B', 'C', 'D'}; % Healthy 'A' first
file_numbers = {'001', '002', '003', '004'};
fft_data_type_suffix = '_FreeVib_Combined_FFT_Data.mat';

% --- Run Limit ---
max_runs_per_file = 60;
fprintf('!!! Limiting processing to the first %d runs per input file !!!\n', max_runs_per_file);

% --- Conditional Data for Grouping ---
grouping_variable = 'speed'; % 'speed' or 'temperature'
speed_data_type_suffix = '_Concatenated_Speeds.mat';
temp_data_type_suffix  = '_Temp.mat';

% --- Sensor Selection ---
sensorName = 'A2146_18A';

% --- Grouping & Averaging (Applied AFTER limiting runs per file) ---
group_size = 5;
fprintf('INFO: Averaging FFTs within   of size %d based on %s (after limiting runs per file).\n', group_size, grouping_variable);

% --- MODAL FREQUENCY ANALYSIS (Applied AFTER limiting runs) ---
analyze_specific_mode = true;
modal_frequencies = [3.21, 8.43, 10.24, 12.45, 15.06, 17.87];
selected_mode_index = 4;
modal_bandwidth = 1.0;

% --- RMSE Configuration ---
use_weighted_rmse = false; % Standard RMSE
di_type_label = 'RMSE';
fprintf('INFO: Using %s for DI calculation between averaged  .\n', upper(di_type_label));

% --- Conditional Features for AE Input ---
useConditionalInput = true;

% --- K-FOLD CROSS-VALIDATION (on Healthy  ) ---
num_folds = 5;

% --- Network Architecture ---
user_defined_hidden_layers = [10, 7, 5, 7, 10]; % EXAMPLE
fprintf('Using USER-DEFINED hidden layers: [%s]\n', num2str(user_defined_hidden_layers));
activation_function = 'poslin';
output_activation_function = 'purelin';
regularization_param = 1e-3;

% --- Training Parameters ---
max_epochs      = 300;
perf_goal       = 1e-5;
min_grad        = 1e-9;
max_fail        = 50;
do_standardise  = true;

% --- Plotting / Saving ---
plot_recon_examples = true;
num_recon_examples_per_state = 3;
plot_peak_freq_diff = true;
% plot_healthy_peak_distrib was for healthy only, now we do all states
plot_overall_avg_ffts = true;

%% -------------- Setup Conditional Variable Loading -----------
conditional_data_suffix = '';
conditional_variable_name = '';
load_conditional_data_fcn = [];
if strcmpi(grouping_variable, 'speed');
    conditional_data_suffix = speed_data_type_suffix;
    conditional_variable_name = 'Speed';
    load_conditional_data_fcn = @(filepath) load_speed_data_internal(filepath);
elseif strcmpi(grouping_variable, 'temperature');
    conditional_data_suffix = temp_data_type_suffix;
    conditional_variable_name = 'Temperature';
    load_conditional_data_fcn = @(filepath) load_temp_data_internal(filepath, 'groupData', 'TempA');
else error('Invalid grouping_variable specified.');
end
fprintf('Selected grouping variable: %s\n', conditional_variable_name);

%% -------------- 1) LOAD LIMITED RUNS, FILTER, (Collect Peaks), SORT, GROUP, AVERAGE (All States) ---------------
all_states_avg_data = struct('prefix_char', {}, 'avg_fft_data_modal', {}, 'avg_conditional_data', {}, 'num_groups', {});
all_states_peak_freqs_modal_indiv = cell(1, length(damage_state_prefixes)); % <<< NEW: Store individual peaks for ALL states >>>

freq_axis = [];
N_freq = 0;
is_freq_axis_established = false;
freq_axis_fft_modal = [];
N_freq_fft_modal = 0;
freq_select_idx_modal = [];

fprintf('===== Starting Data Loading (Max %d runs/file), Filtering, Grouping, Averaging =====\n', max_runs_per_file);
for state_idx = 1:length(damage_state_prefixes)
    current_state_prefix = damage_state_prefixes{state_idx};
    fprintf('\n===== Processing State "%s" =====\n', current_state_prefix);
    
    state_fft_data_unfiltered_limited = [];
    state_conditional_data_limited = [];
    state_total_runs_loaded = 0;
    
    for i_file = 1:length(file_numbers)
        current_file_num_str = file_numbers{i_file};
        current_file_base = [current_state_prefix, current_file_num_str];
        current_fft_file = [current_file_base, fft_data_type_suffix];
        current_conditional_file = [current_file_base, conditional_data_suffix];
        fprintf('--- Loading file set: %s (Max %d runs) ---\n', current_file_base, max_runs_per_file);
        
        fft_filepath = fullfile(data_folder, current_fft_file);
        if ~exist(fft_filepath, 'file');
            warning('FFT file not found: %s.', fft_filepath);
            continue;
        end
        try loaded_fft_data = load(fft_filepath, 'FFT_Data');
        catch ME;
            warning('Failed to load FFT %s: %s.', current_fft_file, ME.message);
            continue;
        end
        if ~isfield(loaded_fft_data, 'FFT_Data') || ~isfield(loaded_fft_data.FFT_Data, sensorName) || ...
            ~isfield(loaded_fft_data.FFT_Data.(sensorName), 'FFT') || ~isfield(loaded_fft_data.FFT_Data.(sensorName), 'Frequency_Axis')
            warning('Required FFT structure/sensor missing in %s.', current_fft_file);
            clear loaded_fft_data;
            continue;
        end
        sensor_data = loaded_fft_data.FFT_Data.(sensorName);
        fft_data_all_runs_in_file = sensor_data.FFT;
        freq_axis_current = sensor_data.Frequency_Axis(:);
        N_freq_current = size(fft_data_all_runs_in_file, 2);
        num_runs_available_fft = size(fft_data_all_runs_in_file, 1);
        clear sensor_data loaded_fft_data;
        
        conditional_filepath = fullfile(data_folder, current_conditional_file);
        conditional_data_all_runs_in_file = [];
        success_cond = false;
        if exist(conditional_filepath, 'file');
            try [conditional_data_all_runs_in_file, success_cond] = load_conditional_data_fcn(conditional_filepath);
                if success_cond;
                    conditional_data_all_runs_in_file = conditional_data_all_runs_in_file(:);
                end;
            catch ME;
                warning('Failed to load %s file %s: %s.', conditional_variable_name, current_conditional_file, ME.message);
            end;
        else warning('%s file not found: %s.', conditional_variable_name, conditional_filepath);
        end
        if ~success_cond || isempty(conditional_data_all_runs_in_file);
            warning('Skipping file set %s due to missing/failed conditional data.', current_file_base);
            continue;
        end
        num_runs_available_cond = length(conditional_data_all_runs_in_file);
        
        num_runs_available = min(num_runs_available_fft, num_runs_available_cond);
        num_runs_to_take = min(num_runs_available, max_runs_per_file);
        
        if num_runs_to_take < max_runs_per_file && num_runs_to_take == num_runs_available;
            fprintf('  Loaded all available %d runs (< limit %d).\n', num_runs_to_take, max_runs_per_file);
        elseif num_runs_to_take < num_runs_available;
            fprintf('  Taking first %d / %d available runs (limit %d).\n', num_runs_to_take, num_runs_available, max_runs_per_file);
        else fprintf('  Loaded %d runs (limit %d).\n', num_runs_to_take, max_runs_per_file);
        end
        if num_runs_to_take == 0;
            warning('Zero consistent runs to take from %s.', current_file_base);
            continue;
        end
        
        if ~is_freq_axis_established;
            freq_axis = freq_axis_current;
            N_freq = N_freq_current;
            is_freq_axis_established = true;
            fprintf('Established GLOBAL frequency axis (%d bins) from %s.\n', N_freq, current_fft_file);
        else if N_freq_current ~= N_freq || length(freq_axis_current) ~= N_freq || max(abs(freq_axis_current - freq_axis)) > 1e-9;
            warning('Frequency axis mismatch in %s. Skipping.', current_fft_file);
            continue;
        end;
    end
    
    state_fft_data_unfiltered_limited = [state_fft_data_unfiltered_limited;
    fft_data_all_runs_in_file(1:num_runs_to_take, :)];
    state_conditional_data_limited = [state_conditional_data_limited;
    conditional_data_all_runs_in_file(1:num_runs_to_take)];
    state_total_runs_loaded = state_total_runs_loaded + num_runs_to_take;
    fprintf('Added %d runs from %s. Total "%s": %d\n', num_runs_to_take, current_file_base, current_state_prefix, state_total_runs_loaded);
    clear fft_data_all_runs_in_file freq_axis_current conditional_data_all_runs_in_file;
end % End file loop

if state_total_runs_loaded == 0;
    warning('State "%s" has 0 loaded runs. Skipping further processing for this state.', current_state_prefix);
    continue;
end
if state_total_runs_loaded < group_size && state_idx > 1;
    warning('State "%s" has only %d loaded runs < group_size %d. Will not form   for AE but will plot peak dist.', current_state_prefix, state_total_runs_loaded, group_size);
end
fprintf('State "%s": Loaded %d total runs (after file limits).\n', current_state_prefix, state_total_runs_loaded);

if analyze_specific_mode
    if isempty(freq_axis_fft_modal);
        center_freq = modal_frequencies(selected_mode_index);
        freq_min_mode = center_freq - modal_bandwidth;
        freq_max_mode = center_freq + modal_bandwidth;
        fprintf('Defining modal band for Mode %d: [%.2f Hz, %.2f Hz]...\n', selected_mode_index, freq_min_mode, freq_max_mode);
        freq_select_idx_modal = find((freq_axis >= freq_min_mode) & (freq_axis <= freq_max_mode));
        if isempty(freq_select_idx_modal);
            error('No bins found for modal band.');
        end;
        freq_axis_fft_modal = freq_axis(freq_select_idx_modal);
        N_freq_fft_modal = length(freq_axis_fft_modal);
        fprintf('  Selected %d modal bins (Actual: %.2f-%.2f Hz).\n', N_freq_fft_modal, min(freq_axis_fft_modal), max(freq_axis_fft_modal));
    end
    state_fft_data_modal_limited = state_fft_data_unfiltered_limited(:, freq_select_idx_modal);
    fprintf('  Applied modal filter to state "%s".\n', current_state_prefix);
else state_fft_data_modal_limited = state_fft_data_unfiltered_limited;
    if isempty(freq_axis_fft_modal);
        freq_axis_fft_modal = freq_axis;
        N_freq_fft_modal = N_freq;
    end;
end

% <<< Calculate and Store Individual Modal Peak Frequencies for this state >>>
if ~isempty(state_fft_data_modal_limited) && ~isempty(freq_axis_fft_modal)
    num_runs_for_peak_dist = size(state_fft_data_modal_limited, 1);
    current_state_peaks = NaN(num_runs_for_peak_dist, 1);
    for r_idx = 1:num_runs_for_peak_dist
        current_state_peaks(r_idx) = find_peak_frequency_interp(state_fft_data_modal_limited(r_idx, :)', freq_axis_fft_modal);
    end
    all_states_peak_freqs_modal_indiv{state_idx} = current_state_peaks;
    fprintf('  Calculated %d individual modal peak frequencies for State %s.\n', sum(~isnan(current_state_peaks)), current_state_prefix);
else
    all_states_peak_freqs_modal_indiv{state_idx} = [];
end
clear state_fft_data_unfiltered_limited; % Done with this

% Proceed with sorting, grouping, averaging ONLY if enough runs for at least one group
if state_total_runs_loaded >= group_size
    fprintf('  Sorting %d runs for state "%s" by %s...\n', state_total_runs_loaded, current_state_prefix, conditional_variable_name);
    [sorted_conditional_vals, sort_indices] = sort(state_conditional_data_limited);
    sorted_fft_data_modal_limited = state_fft_data_modal_limited(sort_indices, :);
    fprintf('  State "%s" data sorted. %s range: %.2f to %.2f\n', current_state_prefix, conditional_variable_name, sorted_conditional_vals(1), sorted_conditional_vals(end));
    num_groups_state = floor(state_total_runs_loaded / group_size);
    state_avg_ffts = NaN(num_groups_state, N_freq_fft_modal);
    state_avg_conditionals = NaN(num_groups_state, 1);
    fprintf('  Grouping into %d   of size %d...\n', num_groups_state, group_size);
    for g = 1:num_groups_state;
        group_indices = ( (g-1)*group_size + 1 ) : (g*group_size) ;
        group_fft = sorted_fft_data_modal_limited(group_indices, :);
        group_cond = sorted_conditional_vals(group_indices);
        state_avg_ffts(g, :) = mean(abs(group_fft), 1);
        state_avg_conditionals(g) = mean(group_cond);
    end
    idx_store = length(all_states_avg_data) + 1; %s": Created %d averaged  .\n', current_state_prefix, num_groups_state);
    all_states_avg_data(idx_store).prefix_char = current_state_prefix;
    all_states_avg_data(idx_store).avg_fft_data_modal = state_avg_ffts'; all_states_avg_data(idx_store).avg_conditional_data = state_avg_conditionals(:); all_states_avg_data(idx_store).num_groups = num_groups_state; fprintf('State " %s": Created %d averaged  .\n', current_state_prefix, num_groups_state);
    clear sorted_fft_data_modal_limited sorted_conditional_vals state_avg_ffts state_avg_conditionals;
end
clear state_conditional_data_limited; % Clear remaining state-specific temp data
end % End state loop

% --- Plot Individual Modal Peak Frequency Distributions for All States ---
colors_kde = {'b', 'g', [1 0.5 0], 'r', 'g', 'c'}; % Ensure enough colors
figure('Name', 'Modal Peak Frequency Distributions (All States - Individual Limited Runs)');
hold on;
grid on;

% --- NEW: Define the desired display labels for the legend ---
kde_display_labels = {'Healthy', 'Damage A', 'Damage B', 'Damage C'};

legend_entries_kde = {};
plot_handles_kde = [];
for state_idx_kde = 1:length(all_states_peak_freqs_modal_indiv)
    current_peaks = all_states_peak_freqs_modal_indiv{state_idx_kde};
    current_prefix_kde = damage_state_prefixes{state_idx_kde}; % Keep for messages

    if ~isempty(current_peaks) && sum(~isnan(current_peaks)) > 1 % ksdensity needs at least 2 points
        valid_peaks = current_peaks(~isnan(current_peaks));
        [f_density, xi_density] = ksdensity(valid_peaks);
        line_color_kde = colors_kde{mod(state_idx_kde - 1, length(colors_kde)) + 1};
        h_kde = plot(xi_density, f_density, 'Color', line_color_kde, 'LineWidth', 2);
        plot_handles_kde(end+1) = h_kde;
        
        % --- MODIFIED: Use the new display label for the legend ---
        if state_idx_kde <= length(kde_display_labels)
            display_label = kde_display_labels{state_idx_kde};
        else
            display_label = sprintf('State %s', current_prefix_kde); % Fallback
        end
        legend_entries_kde{end+1} = sprintf('%s (Med: %.2f Hz)', display_label, median(valid_peaks,'omitnan'));

    else
        fprintf('Skipping KDE plot for State %s: not enough valid peak data.\n', current_prefix_kde);
    end
end
xlabel('Peak Frequency (Hz) - Modal Band (Individual Limited Runs)');
ylabel('Probability Density');
title('Distribution of Modal Peak Frequencies by State (KDE)');
if ~isempty(plot_handles_kde);
    legend(plot_handles_kde, legend_entries_kde, 'Location', 'best');
end
hold off;
fprintf('==============================================================================\n');


if isempty(freq_axis_fft_modal);
    error('Modal frequency axis not defined.');
end;
N_freq_fft = N_freq_fft_modal;
healthy_state_struct_idx = find(strcmp({all_states_avg_data.prefix_char}, healthy_base_prefix)); % Find index in the struct
if isempty(healthy_state_struct_idx);
    error('Healthy state data ("%s") not found after averaging/filtering.', healthy_base_prefix);
end
Y_avg_runs_orig_h = all_states_avg_data(healthy_state_struct_idx).avg_fft_data_modal;
C_avg_runs_h = all_states_avg_data(healthy_state_struct_idx).avg_conditional_data;
num_healthy_groups = all_states_avg_data(healthy_state_struct_idx).num_groups;
if num_healthy_groups < num_folds;
    error('Number of healthy   (%d) < num_folds (%d).', num_healthy_groups, num_folds);
end;
fprintf('\nExtracted %d averaged   for Healthy state "%s".\n', num_healthy_groups, healthy_base_prefix);

%% -------------- 2) ASSEMBLE HEALTHY AVERAGED DATASET FOR AE --------------
% (Same as v6)
fprintf('Assembling healthy averaged dataset for AE...\n');
extra_dim = 0;
if useConditionalInput;
    extra_dim = 1;
    fprintf(' Including average %s as conditional input.\n', conditional_variable_name);
end;
input_dim_run = N_freq_fft + extra_dim;
output_dim_run = N_freq_fft;
X_avg_runs_h = zeros(input_dim_run, num_healthy_groups);
X_avg_runs_h(1:N_freq_fft, :) = Y_avg_runs_orig_h;
if useConditionalInput;
    X_avg_runs_h(N_freq_fft + 1, :) = C_avg_runs_h(:)'; end; Y_avg_runs_h_target = Y_avg_runs_orig_h;
    
    %% -------------- 3) STANDARDISE AVERAGED HEALTHY DATA --------------
    % (Same as v6)
    mu_X_avg = [];
    std_X_avg = [];
    mu_Y_avg = [];
    std_Y_avg = [];
    X_avg_input_runs = [];
    Y_avg_input_runs = [];
    if do_standardise;
        fprintf('Standardising healthy averaged run data...\n');
        mu_X_avg = mean(X_avg_runs_h, 2);
        std_X_avg = std(X_avg_runs_h, 0, 2);
        std_X_avg(std_X_avg < 1e-12) = 1e-12;
        mu_Y_avg = mean(Y_avg_runs_h_target, 2);
        std_Y_avg = std(Y_avg_runs_h_target, 0, 2);
        std_Y_avg(std_Y_avg < 1e-12) = 1e-12;
        X_avg_input_runs = (X_avg_runs_h - mu_X_avg) ./ std_X_avg;
        Y_avg_input_runs = (Y_avg_runs_h_target - mu_Y_avg) ./ std_Y_avg;
        fprintf('  Z-score standardisation complete.\n');
    else fprintf('Skipping standardisation.\n');
        X_avg_input_runs = X_avg_runs_h;
        Y_avg_input_runs = Y_avg_runs_h_target;
        mu_Y_avg = mean(Y_avg_runs_h_target, 2);
        std_Y_avg = std(Y_avg_runs_h_target, 0, 2);
        std_Y_avg(std_Y_avg < 1e-12) = 1e-12;
    end;
    clear X_avg_runs_h;
    
    %% ------------- 4) K-FOLD CV on Averaged Healthy Data -------------
    % (Using user_defined_hidden_layers)
    fprintf('\n===== Starting %d-Fold CV on %d Healthy Averaged   (Baseline: %s) =====\n', num_folds, num_healthy_groups, upper(di_type_label));
    rng(0,'twister');
    cv_avg = cvpartition(num_healthy_groups, 'KFold', num_folds);
    all_val_indices_groups = cell(num_folds, 1);
    all_val_recon_errors_groups = cell(num_folds, 1);
    all_val_predictions_orig_groups = cell(num_folds, 1);
    trained_nets = cell(num_folds, 1);
    for k = 1:num_folds;
        fprintf('\n--- Processing Fold %d of %d ---\n', k, num_folds);
        train_group_indices = find(training(cv_avg, k));
        val_group_indices = find(test(cv_avg, k));
        num_train_groups_k = length(train_group_indices);
        num_val_groups_k = length(val_group_indices);
        fprintf('  Fold %d: Training on %d  , Validating on %d  .\n', k, num_train_groups_k, num_val_groups_k);
        X_train_k = X_avg_input_runs(:, train_group_indices);
        Y_train_k = Y_avg_input_runs(:, train_group_indices);
        X_val_k = X_avg_input_runs(:, val_group_indices);
        Y_val_orig_k = Y_avg_runs_orig_h(:, val_group_indices);
        X_k_combined = [X_train_k, X_val_k];
        Y_k_combined = [Y_train_k, Y_avg_input_runs(:, val_group_indices)];
        fprintf('  Building and Training AE network for Fold %d...\n', k);
        net_k = feedforwardnet(user_defined_hidden_layers, 'trainscg');
        net_k = configure(net_k, X_train_k, Y_train_k);
        for i_layer = 1:length(user_defined_hidden_layers);
            try net_k.layers{i_layer}.transferFcn = activation_function;
            catch;
            end;
        end;
        try net_k.layers{net_k.numLayers}.transferFcn = output_activation_function;
        catch;
        end;
        net_k.performFcn = 'mse';
        net_k.performParam.regularization = regularization_param;
        net_k.performParam.normalization = 'standard';
        net_k.trainParam.epochs = max_epochs;
        net_k.trainParam.goal = perf_goal;
        net_k.trainParam.min_grad = min_grad;
        net_k.trainParam.max_fail = max_fail;
        net_k.trainParam.showWindow = false;
        net_k.trainParam.showCommandLine = false;
        net_k.divideFcn = 'divideind';
        net_k.divideParam.trainInd = 1:num_train_groups_k;
        net_k.divideParam.valInd = (num_train_groups_k+1):(num_train_groups_k+num_val_groups_k);
        net_k.divideParam.testInd = [];
        if num_train_groups_k > 0 && num_val_groups_k > 0;
            [net_k, ~] = train(net_k, X_k_combined, Y_k_combined);
            trained_nets{k} = net_k;
        else warning('Fold %d: Skipping training.', k);
            trained_nets{k} = [];
        end;
        fprintf('  Predicting & Calculating recon %s for validation   (Fold %d)...\n', upper(di_type_label), k);
        val_errors_k = NaN(num_val_groups_k, 1);
        Y_val_pred_orig_k = NaN(output_dim_run, num_val_groups_k);
        if ~isempty(trained_nets{k});
            Y_val_pred_norm_k = trained_nets{k}(X_val_k);
            if do_standardise && ~isempty(mu_Y_avg) && ~isempty(std_Y_avg);
                Y_val_pred_orig_k = (Y_val_pred_norm_k .* std_Y_avg) + mu_Y_avg;
            else Y_val_pred_orig_k = Y_val_pred_norm_k;
            end;
            if size(Y_val_pred_orig_k, 2) == num_val_groups_k && size(Y_val_orig_k, 2) == num_val_groups_k;
                parfor r = 1:num_val_groups_k;
                    original_avg_fft = Y_val_orig_k(:, r);
                    reconstructed_avg_fft = Y_val_pred_orig_k(:, r);
                    squared_error = (original_avg_fft - reconstructed_avg_fft).^2;
                    val_errors_k(r) = sqrt(mean(squared_error));
                end;
                fprintf('   Calculated %d %s values for fold %d.\n', sum(~isnan(val_errors_k)), upper(di_type_label), k);
            else warning('Fold %d: Pred/Orig size mismatch.', k);
            end;
        else warning('Fold %d: Network training failed.', k);
        end;
        all_val_indices_groups{k} = val_group_indices;
        all_val_recon_errors_groups{k} = val_errors_k;
        all_val_predictions_orig_groups{k} = Y_val_pred_orig_k;
        clear X_train_k Y_train_k X_val_k Y_val_orig_k X_k_combined Y_k_combined net_k val_errors_k Y_val_pred_norm_k Y_val_pred_orig_k;
    end
    fprintf('\n===== K-Fold Cross-Validation on Averaged Data Finished =====\n');
    
    %% -------------- 5) CALCULATE HEALTHY BASELINE from Averaged Healthy CV Errors -------------
    % (Same as v6)
    fprintf('\nCalculating robust healthy baseline from %d-Fold CV results (Averaged   %s)...\n', num_folds, upper(di_type_label));
    mu_Error_healthy_cv = NaN;
    sigma_Error_healthy_cv = NaN;
    combined_val_Errors_groups = [];
    for k_fold = 1:num_folds;
        if ~isempty(all_val_recon_errors_groups{k_fold});
            combined_val_Errors_groups = [combined_val_Errors_groups;
            all_val_recon_errors_groups{k_fold}(:)];
        end;
    end;
    valid_Errors_h_groups = combined_val_Errors_groups(~isnan(combined_val_Errors_groups));
    if isempty(valid_Errors_h_groups);
        error('No valid %s values found across CV folds for averaged  .', upper(di_type_label));
    else mu_Error_healthy_cv = mean(valid_Errors_h_groups);
        sigma_Error_healthy_cv = std(valid_Errors_h_groups);
        fprintf('  Calculated Avg Group Recon %s Baseline: mu=%.4g, sigma=%.4g (N=%d  )\n', upper(di_type_label), mu_Error_healthy_cv, sigma_Error_healthy_cv, length(valid_Errors_h_groups));
        if isempty(sigma_Error_healthy_cv) || isnan(sigma_Error_healthy_cv) || sigma_Error_healthy_cv < 1e-12;
            sigma_Error_healthy_cv = 1e-12;
            warning('CV Recon %s std dev too small/zero.', upper(di_type_label));
        end;
    end;
    median_Error_healthy_cv = median(valid_Errors_h_groups);
    mad_Error_healthy_cv = mad(valid_Errors_h_groups, 1);
    if mad_Error_healthy_cv < 1e-12;
        warning('Healthy MAD (%s) is near zero.', upper(di_type_label));
        mad_Error_healthy_cv = 1e-12;
    end;
    fprintf('  Calculated Robust Avg Group %s Baseline: median=%.4g, MAD=%.4g\n', upper(di_type_label), median_Error_healthy_cv, mad_Error_healthy_cv);
    clear combined_val_Errors_groups;
    DI_healthy_groups = [];
    if ~isempty(valid_Errors_h_groups) && ~isnan(mu_Error_healthy_cv) && sigma_Error_healthy_cv > 0;
        DI_healthy_groups = (valid_Errors_h_groups - mu_Error_healthy_cv) / sigma_Error_healthy_cv;
    end;
    
    %% -------------- 6) TRAIN FINAL AE on ALL Averaged Healthy Data ---------------
    % (Using user_defined_hidden_layers)
    fprintf('\n===== Training Final AE Model on ALL %d Healthy Averaged   =====\n', num_healthy_groups);
    net_final = feedforwardnet(user_defined_hidden_layers, 'trainscg');
    net_final = configure(net_final, X_avg_input_runs, Y_avg_input_runs);
    for i_layer = 1:length(user_defined_hidden_layers);
        try net_final.layers{i_layer}.transferFcn = activation_function;
        catch;
        end;
    end;
    try net_final.layers{net_final.numLayers}.transferFcn = output_activation_function;
    catch;
    end;
    net_final.performFcn = 'mse';
    net_final.performParam.regularization = 0;
    net_final.performParam.normalization = 'standard';
    net_final.trainParam.epochs = max_epochs * 2;
    net_final.trainParam.goal = perf_goal / 10;
    net_final.trainParam.min_grad = min_grad;
    net_final.trainParam.showWindow = true;
    net_final.trainParam.showCommandLine = true;
    net_final.divideFcn = 'dividetrain';
    net_final.divideParam = struct();
    [net_final, tr_final] = train(net_final, X_avg_input_runs, Y_avg_input_runs);
    fprintf('Final AE model training finished. Stop reason: %s (Epochs: %d)\n', tr_final.stop, tr_final.best_epoch);
    clear X_avg_input_runs Y_avg_input_runs;
    
    %% -------------- 7) EVALUATE DAMAGE STATES (using Averaged Data) ---------------
    % (Corrected for DI_damage_groups error and scatter plot colors)
    fprintf('\n===== Evaluating Damage States using Averaged Group Data =====\n');
    
    % --- Define markers and colors (as per user's provided snippet) ---
    markers = {'o', 's', '^', 'd', 'v', '<', '>', 'p', 'h'};
    colors = {'b', 'g', [1 0.5 0], 'r', 'g', 'c', [0.5 0 0.5]}; % Blue, Red, Orange, Magenta, Green, Cyan, Purple
    % Desired order for DI plot: Healthy=colors{1}(Blue), DmgB=colors{2}(Red), DmgC=colors{3}(Orange), DmgD=colors{4}(Magenta)
    
    % --- Initialize variables ---
    all_DIs = [];
    all_positions = [];
    current_position = 0;
    case_boundaries = [0];
    case_avg_DIs = [];
    case_run_Errors = {}; % To store RMSEs for each case
    
    % Initialize cell arrays for storing original and predicted FFTs for damage states
    % (Assuming damage_state_prefixes is defined earlier, e.g., {'A', 'B', 'C', 'D'})
    num_total_states = length(damage_state_prefixes);
    num_damage_states = num_total_states - 1; % Exclude healthy state 'A'
    all_Y_dmg_avg_orig_by_case = cell(1, num_damage_states);
    all_Y_dmg_avg_pred_orig_by_case = cell(1, num_damage_states);
    
    % --- Setup Figure for DI Plot ---
    figDI_name = sprintf('%s-Based DIs (Averaged  , Mode %d Focus)', upper(di_type_label), selected_mode_index);
    figDI = findobj('Type', 'Figure', 'Name', figDI_name);
    if isempty(figDI)
        figDI = figure('Name', figDI_name, 'Color','w', 'Position',[100,100,1000,600]);
    else
        figure(figDI); % Bring to front
        clf(figDI); % Clear previous contents
    end
    axDI = gca;
    hold(axDI, 'on');
    grid(axDI, 'on');
    box(axDI, 'on');
    
    plot_handles = [];
    legend_labels = {}; % Base labels, will be modified in Section 8
    case_midpoints = [];
    case_labels = {}; % Base labels, will be modified in Section 8
    
    % --- Healthy State DIs ---
    healthy_label_short_for_legend = sprintf('Healthy   (%s)', upper(di_type_label));
    
    if exist('DI_healthy_groups','var') && ~isempty(DI_healthy_groups) && ~all(isnan(DI_healthy_groups))
        avg_healthy_DI = mean(DI_healthy_groups(~isnan(DI_healthy_groups)));
        if isnan(avg_healthy_DI);
            avg_healthy_DI=0;
        end
        case_avg_DIs = [avg_healthy_DI];
        if exist('valid_Errors_h_groups', 'var')
            case_run_Errors{1} = valid_Errors_h_groups;
        else
            case_run_Errors{1} = []; % Ensure cell is populated
        end
        
        num_healthy_plot = length(DI_healthy_groups);
        healthy_positions = current_position + (1:num_healthy_plot);
        
        h_healthy = scatter(axDI, healthy_positions, DI_healthy_groups, 50, colors{1}, markers{1}, 'filled', 'MarkerFaceAlpha', 0.4, 'DisplayName', healthy_label_short_for_legend);
        plot_handles(end+1) = h_healthy;
        legend_labels{end+1} = healthy_label_short_for_legend;
        
        all_DIs = [all_DIs;
        DI_healthy_groups(:)];
        all_positions = [all_positions;
        healthy_positions(:)];
        current_position = current_position + num_healthy_plot;
        case_boundaries = [case_boundaries, current_position];
        case_midpoints = [mean(healthy_positions(~isnan(DI_healthy_groups)))]; % Use only valid positions for mean
        case_labels = {healthy_label_short_for_legend};
    else
        warning('DI_healthy_groups not found, empty, or all NaNs for Healthy state. Plotting skipped.');
        case_avg_DIs = [NaN];
        case_run_Errors{1} = [];
        case_midpoints = [current_position + 0.5];
        case_labels = {sprintf('Healthy (No Data)')};
        case_boundaries = [case_boundaries, current_position];
    end
    
    % --- Damage States DIs ---
    % Note: The user's provided loop iterates through `all_states_avg_data`.
    % `damage_case_counter` will track damage states (B=1, C=2, D=3 etc.)
    damage_case_counter = 0;
    
    % This loop structure is from the user's provided snippet for Section 7
    for state_idx_loop = 1:length(all_states_avg_data)
        current_avg_data = all_states_avg_data(state_idx_loop);
        
        if strcmp(current_avg_data.prefix_char, healthy_base_prefix)
            continue; % Skip healthy state, already processed
        end
        
        damage_case_counter = damage_case_counter + 1; % This is 1 for B, 2 for C, etc.
        base_dmg_prefix = current_avg_data.prefix_char;
        fprintf('\n======= Evaluating Damage State: %s (Averaged  ) =======\n', base_dmg_prefix);
        
        Y_avg_runs_orig_d = current_avg_data.avg_fft_data_modal;
        C_avg_runs_d = current_avg_data.avg_conditional_data;
        num_dmg_groups = current_avg_data.num_groups;
        
        damage_case_label_for_legend = sprintf('Damage %s   (%s)', base_dmg_prefix, upper(di_type_label));
        
        if num_dmg_groups == 0
            warning('No averaged   for %s. Skipping evaluation.', base_dmg_prefix);
            case_avg_DIs = [case_avg_DIs, NaN];
            case_run_Errors{damage_case_counter+1} = [];
            case_boundaries = [case_boundaries, current_position];
            mid_pos = current_position + 0.5; % Simplified placeholder
            if length(case_boundaries) > 1 && case_boundaries(end) > case_boundaries(end-1);
                mid_pos = case_boundaries(end-1) + 0.5 * (case_boundaries(end) - case_boundaries(end-1));
            end
            if isnan(mid_pos) || isinf(mid_pos);
                mid_pos = current_position + 0.5;
            end
            case_midpoints = [case_midpoints, mid_pos];
            case_labels = [case_labels, sprintf('Damage %s (No Data)', base_dmg_prefix)];
            continue;
        end
        
        % Store original FFTs for reconstruction examples
        % damage_case_counter is 1 for B, 2 for C, etc.
        if damage_case_counter <= num_damage_states
            all_Y_dmg_avg_orig_by_case{damage_case_counter} = Y_avg_runs_orig_d;
        else
            warning('damage_case_counter (%d) exceeds allocated size for all_Y_dmg_avg_orig_by_case (%d)', damage_case_counter, num_damage_states);
        end
        
        X_avg_runs_d = zeros(input_dim_run, num_dmg_groups);
        X_avg_runs_d(1:N_freq_fft, :) = Y_avg_runs_orig_d;
        if useConditionalInput;
            X_avg_runs_d(N_freq_fft + 1, :) = C_avg_runs_d(:)'; end
            
            if do_standardise && exist('mu_X_avg','var') && ~isempty(mu_X_avg) && exist('std_X_avg','var') && ~isempty(std_X_avg)
                X_avg_input_d = (X_avg_runs_d - mu_X_avg) ./ std_X_avg;
            else
                X_avg_input_d = X_avg_runs_d;
            end
            X_avg_input_d(isnan(X_avg_input_d)) = 0;
            
            fprintf('  Predicting using Final AE model for %d   of %s...\n', num_dmg_groups, base_dmg_prefix);
            Y_avg_pred_norm_d = net_final(X_avg_input_d);
            
            if do_standardise && exist('mu_Y_avg','var') && ~isempty(mu_Y_avg) && exist('std_Y_avg','var') && ~isempty(std_Y_avg)
                Y_avg_pred_orig_d = (Y_avg_pred_norm_d .* std_Y_avg) + mu_Y_avg;
            else
                Y_avg_pred_orig_d = Y_avg_pred_norm_d;
            end
            
            if damage_case_counter <= num_damage_states
                all_Y_dmg_avg_pred_orig_by_case{damage_case_counter} = Y_avg_pred_orig_d;
            else
                warning('damage_case_counter (%d) exceeds allocated size for all_Y_dmg_avg_pred_orig_by_case (%d)', damage_case_counter, num_damage_states);
            end
            
            fprintf('  Calculating reconstruction %s and DIs for %d   of %s...\n', upper(di_type_label), num_dmg_groups, base_dmg_prefix);
            DI_damage_groups_current_state = []; % Initialize for current state to avoid scope issues
            avg_damage_DI_groups = NaN;
            dmg_group_Errors = NaN(num_dmg_groups, 1);
            
            if size(Y_avg_pred_orig_d, 2) == num_dmg_groups && size(Y_avg_runs_orig_d, 2) == num_dmg_groups
                % Using parfor here might require the Parallel Computing Toolbox. If not available, change to 'for'.
                parfor g = 1:num_dmg_groups
                    original_avg_fft_d = Y_avg_runs_orig_d(:, g);
                    reconstructed_avg_fft_d = Y_avg_pred_orig_d(:, g);
                    squared_error_d = (original_avg_fft_d - reconstructed_avg_fft_d).^2;
                    dmg_group_Errors(g) = sqrt(mean(squared_error_d));
                end
                fprintf('   Calculated %d %s values for %s  .\n', sum(~isnan(dmg_group_Errors)), upper(di_type_label), base_dmg_prefix);
            else
                warning('Damage Case %s: Avg Pred/Orig size mismatch. Pred size: %s, Orig size: %s.', base_dmg_prefix, mat2str(size(Y_avg_pred_orig_d)), mat2str(size(Y_avg_runs_orig_d)));
            end
            
            valid_dmg_group_Errors = dmg_group_Errors(~isnan(dmg_group_Errors));
            case_run_Errors{damage_case_counter+1} = valid_dmg_group_Errors;
            
            if isempty(valid_dmg_group_Errors) || ~exist('mu_Error_healthy_cv','var') || isnan(mu_Error_healthy_cv) || ~exist('sigma_Error_healthy_cv','var') || isnan(sigma_Error_healthy_cv) || sigma_Error_healthy_cv <= 1e-9
                warning('Cannot calculate %s-DI for %s. Missing or invalid healthy baseline or no valid errors.', upper(di_type_label), base_dmg_prefix);
                DI_damage_groups_current_state = NaN(num_dmg_groups, 1); % Fill with NaNs if cannot calculate
            else
                DI_damage_groups_current_state = (valid_dmg_group_Errors - mu_Error_healthy_cv) / sigma_Error_healthy_cv;
                avg_damage_DI_groups = mean(DI_damage_groups_current_state(~isnan(DI_damage_groups_current_state)));
                if isnan(avg_damage_DI_groups);
                    avg_damage_DI_groups=0;
                end
                fprintf('  Damage Case %s -> Avg Group %s-DI = %.4g\n', base_dmg_prefix, upper(di_type_label), avg_damage_DI_groups);
            end
            case_avg_DIs = [case_avg_DIs, avg_damage_DI_groups];
            
            case_processed_successfully = false;
            mean_of_valid_damage_positions = NaN; % Initialize for calculating midpoint
            
            if ~isempty(DI_damage_groups_current_state) && ~all(isnan(DI_damage_groups_current_state))
                num_damage_plot = length(DI_damage_groups_current_state);
                damage_positions = current_position + (1:num_damage_plot);
                
                % --- CORRECTED COLOR INDEX ---
                % damage_case_counter is 1 for B (use colors{2}), 2 for C (colors{3}), etc.
                color_idx = damage_case_counter + 1;
                if color_idx > length(colors)
                    warning('Color index %d for damage scatter plot exceeds available colors. Using last defined color.', color_idx);
                    color_idx = length(colors); % Fallback
                end
                
                % --- MARKER INDEX (aligning with colors, starting from markers{2} for damage) ---
                marker_idx_plot = damage_case_counter + 1;
                if marker_idx_plot > length(markers)
                    % Fallback: wrap around available markers, ensuring it's not marker{1} if possible
                    marker_idx_plot = mod(damage_case_counter -1, length(markers)-1) + 2;
                    if marker_idx_plot > length(markers);
                        marker_idx_plot = length(markers);
                    end
                end
                
                h_damage = scatter(axDI, damage_positions, DI_damage_groups_current_state, 60, colors{color_idx}, markers{marker_idx_plot}, 'filled', 'MarkerFaceAlpha', 0.4, 'DisplayName', damage_case_label_for_legend);
                plot_handles(end+1) = h_damage;
                legend_labels{end+1} = damage_case_label_for_legend;
                
                all_DIs = [all_DIs;
                DI_damage_groups_current_state(:)];
                all_positions = [all_positions;
                damage_positions(:)];
                current_position = current_position + num_damage_plot;
                case_processed_successfully = true;
                
                % Calculate mean of positions for valid DIs *before* DI_damage_groups_current_state might be cleared or go out of scope
                valid_indices_for_midpoint = ~isnan(DI_damage_groups_current_state);
                if any(valid_indices_for_midpoint)
                    mean_of_valid_damage_positions = mean(damage_positions(valid_indices_for_midpoint));
                else % If all DIs were NaN but we still plotted positions
                    mean_of_valid_damage_positions = mean(damage_positions);
                end
            end
            
            % Clear variables specific to this damage state iteration, EXCEPT those needed later like DI_damage_groups_current_state if it were used outside this if-block
            % The user's original code cleared DI_damage_groups here. We are using DI_damage_groups_current_state.
            clear Y_avg_runs_orig_d C_avg_runs_d X_avg_runs_d X_avg_input_d Y_avg_pred_norm_d Y_avg_pred_orig_d dmg_group_Errors;
            % DI_damage_groups_current_state is used for mean_of_valid_damage_positions, then can be implicitly cleared by next loop iteration.
            
            case_boundaries = [case_boundaries, current_position];
            if case_processed_successfully && current_position > case_boundaries(end-1)
                if ~isnan(mean_of_valid_damage_positions)
                    case_midpoints = [case_midpoints, mean_of_valid_damage_positions];
                else % Fallback if mean could not be calculated (e.g. no valid points)
                    case_midpoints = [case_midpoints, damage_positions(1) + 0.5*length(damage_positions) - 0.5]; % Rough center
                end
                case_labels = [case_labels, damage_case_label_for_legend];
            else
                mid_pos = current_position + 0.5;
                if length(case_boundaries) > 1 && case_boundaries(end) > case_boundaries(end-1);
                    mid_pos = case_boundaries(end-1) + 0.5 * (case_boundaries(end) - case_boundaries(end-1));
                end
                if isnan(mid_pos) || isinf(mid_pos);
                    mid_pos = current_position + 0.5;
                end
                case_midpoints = [case_midpoints, mid_pos];
                case_labels = [case_labels, sprintf('Damage %s (No Data)', base_dmg_prefix)];
            end
        end % End loop over all_states_avg_data
        
        
        %% -------------- 8) Plotting: DI Scatter, Box Plot of DIs, Overall Avg FFTs, Effectiveness, Avg Conditional Value ---------------
        % --- Finish DI Plot ---
        % (Same as v6)
        fprintf('\nFinishing DI Scatter Plot (Averaged  )...\n');
        figure(figDI); % Ensure the correct figure is current
        axDI = gca; % Get current axes
        hold(axDI, 'on'); % Hold on to add more plots
        
        plot_colors = colors; % Use the 'colors' array defined earlier for plotting
        
        fprintf('  Plotting average DI lines...\n');
        if exist('case_avg_DIs', 'var') && exist('case_boundaries', 'var') && length(case_avg_DIs) == (length(case_boundaries) - 1)
            num_cases_plot = length(case_avg_DIs);
            for i_avg_line = 1:num_cases_plot
                avg_di_value = case_avg_DIs(i_avg_line);
                start_boundary = case_boundaries(i_avg_line);
                end_boundary = case_boundaries(i_avg_line + 1);
                
                if ~isnan(avg_di_value) && (end_boundary > start_boundary)
                    start_pos = start_boundary + 0.5;
                    end_pos = end_boundary + 0.5;
                    
                    % --- NEW COLOR LOGIC TO MATCH KDE PLOT ---
                    % This assumes plot_colors{1} is for Healthy, plot_colors{2} for Damage B,
                    % plot_colors{3} for Damage C, plot_colors{4} for Damage D, etc.
                    if i_avg_line <= length(plot_colors)
                        line_color = plot_colors{i_avg_line};
                    else
                        % Fallback color if i_avg_line exceeds available colors (e.g., black)
                        line_color = 'k';
                        warning('Ran out of predefined colors for average DI line for case index %d.', i_avg_line);
                    end
                    % --- END NEW COLOR LOGIC ---
                    
                    try
                        plot(axDI, [start_pos, end_pos], [avg_di_value, avg_di_value], '-', 'LineWidth', 2, 'Color', line_color, 'HandleVisibility', 'off');
                        % Added 'FontWeight', 'bold' to the text properties
                        text(axDI, end_pos, avg_di_value, sprintf(' %.2f', avg_di_value), 'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom', 'Color', 'k', 'FontSize', 10, 'FontWeight', 'bold');
                    catch ME_avgline
                        warning('Could not plot average line for case %d: %s', i_avg_line, ME_avgline.message);
                    end
                end
            end
        else
            warning('Cannot plot average DI lines. Check ''case_avg_DIs'' and ''case_boundaries''.');
            if exist('case_avg_DIs', 'var');
                disp(['Size of case_avg_DIs: ', num2str(size(case_avg_DIs))]);
            end
            if exist('case_boundaries', 'var');
                disp(['Size of case_boundaries: ', num2str(size(case_boundaries))]);
            end
        end
        
        fprintf('  Plotting case boundary lines...\n');
        if exist('case_boundaries', 'var') && length(case_boundaries) > 2
            relevant_boundaries = case_boundaries(2:end-1);
            for k_bound = 1:length(relevant_boundaries)
                boundary_val = relevant_boundaries(k_bound);
                if boundary_val > case_boundaries(1) && boundary_val < case_boundaries(end)
                    try
                        xline(axDI, boundary_val + 0.5, 'k--', 'LineWidth', 1, 'HandleVisibility', 'off');
                    catch ME_boundline
                        warning('Could not plot boundary line at %.1f: %s', boundary_val + 0.5, ME_boundline.message);
                    end
                end
            end
        else
            warning('Cannot plot boundary lines. Check ''case_boundaries''.');
        end
        
        xlabel(axDI, 'Group Number (Grouped by State)');
        ylabel(axDI, sprintf('%s-Based DI (Averaged  , Mode %d)', upper(di_type_label), selected_mode_index));
        try
            title(axDI, get(figDI,'Name'));
        catch
            title(axDI, sprintf('%s-Based DIs (Averaged  , Mode %d Focus)', upper(di_type_label), selected_mode_index));
        end
        
        % --- NEW: Manually Set X-Axis Labels for DI Scatter Plot ---
        if exist('case_midpoints', 'var') && ~isempty(case_midpoints)
            new_x_labels = {'Healthy', 'Damage A', 'Damage B', 'Damage C'};
            
            valid_midpoints_idx = ~isnan(case_midpoints) & ~isinf(case_midpoints);
            valid_midpoints = case_midpoints(valid_midpoints_idx);
        
            % Use only as many labels as there are valid data groups found
            num_valid_groups = length(valid_midpoints);
            
            if ~isempty(valid_midpoints)
                xticks(axDI, valid_midpoints);
                % Use the new, shorter labels
                xticklabels(axDI, new_x_labels(1:num_valid_groups));
                % Set angle to 0 since labels are shorter
                xtickangle(axDI, 0); 
            else
                xticks(axDI, []);
                xticklabels(axDI, {});
            end
        else
            warning('case_midpoints/labels invalid for xticks.');
            xticks(axDI, []);
            xticklabels(axDI, {});
        end
        
        if ~isempty(all_DIs) && any(isfinite(all_DIs(:)))
            y_max_val = max(all_DIs(isfinite(all_DIs(:))));
            y_min_val = min(all_DIs(isfinite(all_DIs(:))));
            y_range = y_max_val - y_min_val;
            if y_range < 1e-6;
                y_range = 1;
            end
            y_upper_lim = y_max_val + max(0.5, 0.1*y_range);
            y_lower_lim = y_min_val - max(0.5, 0.1*y_range);
            ylim(axDI, [min(-0.5, y_lower_lim), max(1, y_upper_lim)]);
        else
            ylim(axDI, [-2, 8]);
        end
        
        % --- LABEL MODIFICATION FOR DI SCATTER PLOT LEGEND ---
        if exist('plot_handles', 'var') && exist('legend_labels', 'var') && ~isempty(plot_handles) && ~isempty(legend_labels) && length(plot_handles)==length(legend_labels)
            valid_handles_idx = isgraphics(plot_handles);
            if any(valid_handles_idx)
                legend_labels_original = legend_labels(valid_handles_idx);
                % Modify legend labels to replace (RMSE) with (DIs)
                legend_labels_modified_for_plot = strrep(legend_labels_original, sprintf('(%s)', upper(di_type_label)), '');
                legend(plot_handles(valid_handles_idx), legend_labels_modified_for_plot, 'Location','best', 'FontSize', 8); % Use modified labels
            end
        else
            warning('Legend info missing or mismatched for DI scatter plot.');
        end
        hold(axDI, 'off');
        fprintf('DI plot finishing complete.\n');
        
        % --- Box Plot of DIs ---
        fprintf('\nPlotting Per-Group DI comparison (Mode %d Focus)...\n');
        figure('Name', sprintf('Per-Group DI Distribution (Mode %d Focus)', selected_mode_index), 'Color','w');
        axDIBox = gca;
        di_data_for_boxplot = [];
        group_labels_for_boxplot_di = {};
        plot_case_labels_boxplot_di = {};
        
        % String to replace and its replacement
        string_to_replace_in_label = sprintf('(%s)', upper(di_type_label)); % This will be (RMSE)
        replacement_string_for_label = '';
        
        % Healthy DIs
        if exist('healthy_label_short_for_legend', 'var') % Check if it was defined in Sec 7
            healthy_label_short_modified = healthy_label_short_for_legend;
        else
            % Fallback if healthy_label_short_for_legend wasn't created (e.g. no healthy data in Sec 7)
            healthy_label_short_modified = sprintf('Healthy');
            warning('healthy_label_short_for_legend not found from Section 7. Using a default for box plot.');
        end
        
        if exist('DI_healthy_groups','var') && ~isempty(DI_healthy_groups) && ~all(isnan(DI_healthy_groups)) % Added ~all(isnan())
            case_group_DIs{1} = DI_healthy_groups;
            di_data_for_boxplot = [di_data_for_boxplot;
            DI_healthy_groups(:)];
            num_healthy_di_groups = length(DI_healthy_groups);
            % Modify the label for the box plot
            healthy_label_for_boxplot = strrep(healthy_label_short_modified, string_to_replace_in_label, replacement_string_for_label);
            for i=1:num_healthy_di_groups;
                group_labels_for_boxplot_di{end+1} = healthy_label_for_boxplot;
            end
            
            % Ensure plot_case_labels_boxplot_di gets the modified label
            if ~any(strcmp(plot_case_labels_boxplot_di, healthy_label_for_boxplot))
                plot_case_labels_boxplot_di{end+1} = healthy_label_for_boxplot;
            end
        else
            warning('Healthy Group DIs not available for box plot, or all NaNs.');
            % Ensure plot_case_labels_boxplot_di still gets an entry for consistent indexing if needed
            no_data_healthy_label = strrep(sprintf('Healthy (No DI Data) (%s)', upper(di_type_label)), string_to_replace_in_label, replacement_string_for_label);
            if ~any(strcmp(plot_case_labels_boxplot_di, no_data_healthy_label))
                plot_case_labels_boxplot_di{end+1} = no_data_healthy_label;
            end
            if ~exist('case_group_DIs','var') || isempty(case_group_DIs) % Initialize if it wasn't
                case_group_DIs = {};
            end
            case_group_DIs{1} = []; % Ensure it's at least an empty cell for indexing later
        end
        
        % Damage DIs
        num_damage_states_for_boxplot = length(damage_state_prefixes) - 1;
        for i_dmg_case_box = 1:num_damage_states_for_boxplot
            current_dmg_prefix_box = damage_state_prefixes{i_dmg_case_box + 1};
            label_idx_in_case_labels = i_dmg_case_box + 1;
            
            current_label_box_text_final = ''; % This will be the label like "Damage B   (DIs)"
            if label_idx_in_case_labels <= length(case_labels) && ~isempty(case_labels{label_idx_in_case_labels})
                base_label_from_case_labels = case_labels{label_idx_in_case_labels}; % e.g., "Damage B   (RMSE)"
                current_label_box_text_final = strrep(base_label_from_case_labels, string_to_replace_in_label, replacement_string_for_label);
            else
                % Fallback if case_labels is not as expected
                current_label_box_text_final = sprintf('Damage %s   %s', current_dmg_prefix_box, replacement_string_for_label);
            end
            
            start_idx_case_DIs = case_boundaries(i_dmg_case_box + 1) + 1;
            end_idx_case_DIs   = case_boundaries(i_dmg_case_box + 2);
            
            current_damage_case_DIs_box = [];
            if start_idx_case_DIs <= end_idx_case_DIs && end_idx_case_DIs <= length(all_DIs) && start_idx_case_DIs > 0
                current_damage_case_DIs_box = all_DIs(start_idx_case_DIs:end_idx_case_DIs);
                case_group_DIs{i_dmg_case_box+1} = current_damage_case_DIs_box;
            else
                fprintf('Info: DI index issue or no data for boxplot for case %s (Indices: %d to %d, Total DIs: %d).\n', current_label_box_text_final, start_idx_case_DIs, end_idx_case_DIs, length(all_DIs));
                case_group_DIs{i_dmg_case_box+1} = [];
            end
            
            if ~isempty(current_damage_case_DIs_box)
                di_data_for_boxplot = [di_data_for_boxplot;
                current_damage_case_DIs_box(:)];
                num_current_di_box = length(current_damage_case_DIs_box);
                for i=1:num_current_di_box;
                    group_labels_for_boxplot_di{end+1} = current_label_box_text_final;
                end
                
                if ~any(strcmp(plot_case_labels_boxplot_di, current_label_box_text_final))
                    plot_case_labels_boxplot_di{end+1} = current_label_box_text_final;
                end
            else
                fprintf('Info: No DI data found for boxplot for case %s.\n', current_label_box_text_final);
                no_data_label = [strrep(current_label_box_text_final, replacement_string_for_label, ''), '(No Data)']; % e.g. "Damage B   (No Data)"
                if ~any(strcmp(plot_case_labels_boxplot_di, current_label_box_text_final)) && ~any(strcmp(plot_case_labels_boxplot_di, no_data_label))
                    plot_case_labels_boxplot_di{end+1} = no_data_label;
                end
            end
        end
        
    % --- NEW: Manually Set Labels for Box Plot ---
        if ~isempty(di_data_for_boxplot) && ~isempty(group_labels_for_boxplot_di)
            desired_boxplot_labels = {'Healthy', 'Damage A', 'Damage B', 'Damage C'};
            
            % Get the unique groups from the data in their original processing order
            unique_data_groups = unique(group_labels_for_boxplot_di, 'stable');
            
            % Use only as many labels as there are unique data groups
            num_unique_groups = length(unique_data_groups);
            final_boxplot_labels = desired_boxplot_labels(1:num_unique_groups);
            
            % Generate the box plot with the new labels
            boxplot(axDIBox, di_data_for_boxplot, group_labels_for_boxplot_di, ...
                    'Notch', 'on', ...
                    'Labels', final_boxplot_labels, ... % Use new labels
                    'GroupOrder', unique_data_groups);
                    
            ylabel(axDIBox, sprintf('%s-Based DI (Averaged Group)',upper(di_type_label)));
            title(axDIBox, sprintf('Distribution of DIs (Averaged Groups, Mode %d)', selected_mode_index));
            xtickangle(axDIBox, 0); % Set angle to 0 for shorter labels
            grid(axDIBox, 'on');
        else
            title(axDIBox, sprintf('DI Distribution (Avg  , Mode %d) - No Data', selected_mode_index));
            ylabel(axDIBox, sprintf('%s-Based DI',upper(di_type_label)));
            grid(axDIBox, 'on');
            text(0.5, 0.5, 'No DI data for boxplot', 'HorizontalAlignment', 'center', 'Units', 'Normalized', 'Parent', axDIBox);
        end
        
        fprintf('===== DI Summary (Per Group - Mode %d Focus) =====\n', selected_mode_index);
        summary_labels_to_use = {};
        if exist('unique_data_labels','var') && ~isempty(unique_data_labels)
            summary_labels_to_use = unique_data_labels; % These will now have (DIs)
        elseif ~isempty(plot_case_labels_boxplot_di)
            summary_labels_to_use = plot_case_labels_boxplot_di; % Fallback, also should have (DIs)
        end
        
        for i_label = 1:length(summary_labels_to_use)
            label = summary_labels_to_use{i_label};
            if contains(label, '(No Data)');
                continue;
            end
            
            data_subset_di = [];
            % Use the modified healthy label for comparison
            if strcmp(label, healthy_label_short_modified)
                if ~isempty(case_group_DIs) && ~isempty(case_group_DIs{1})
                    data_subset_di = case_group_DIs{1};
                end
            else
                found_match = false;
                for k_prefix = 2:length(damage_state_prefixes)
                    % Construct the expected modified label for comparison
                    expected_dmg_label_part = sprintf('Damage %s  ', damage_state_prefixes{k_prefix});
                    if contains(label, expected_dmg_label_part) && contains(label, replacement_string_for_label)
                        if k_prefix <= length(case_group_DIs) && ~isempty(case_group_DIs{k_prefix})
                            data_subset_di = case_group_DIs{k_prefix};
                            found_match = true;
                            break;
                        end
                    end
                end
                if ~found_match
                    data_subset_di = di_data_for_boxplot(strcmp(group_labels_for_boxplot_di, label));
                end
            end
            
            if ~isempty(data_subset_di)
                fprintf('%s: Mean=%.4g, Median=%.4g, StdDev=%.4g (N=%d  )\n', label, mean(data_subset_di), median(data_subset_di), std(data_subset_di), length(data_subset_di));
            else
                fprintf('%s: No data for summary\n', label);
            end
        end
        fprintf('===========================================================\n');
        
        
        % --- Plot FINAL Average FFTs ---
        if plot_overall_avg_ffts
            fprintf('\nPlotting Overall Average FFT Spectra (Average of Group Averages)...\n');
            figure('Name', sprintf('Overall Average FFT Spectra (Avg of  , Mode %d Focus)', selected_mode_index), 'Color', 'w');
            axAvgFinal = gca;
            hold(axAvgFinal, 'on');
            grid(axAvgFinal, 'on');
            legend_entries_final_avg = {};
            plot_handles_final_avg = [];
            if ~exist('colors_plot', 'var') || isempty(colors_plot)
                colors_plot = colors;
            end
            damage_styles_plot = {'-.', ':', '--', '-.', ':', '--'};
            
            % Plot Healthy Overall Avg
            healthy_struct_idx = find(strcmp({all_states_avg_data.prefix_char}, healthy_base_prefix));
            if ~isempty(healthy_struct_idx) && ~isempty(all_states_avg_data(healthy_struct_idx).avg_fft_data_modal)
                Y_avg_h_for_plot = all_states_avg_data(healthy_struct_idx).avg_fft_data_modal;
                if size(Y_avg_h_for_plot,2) > 0
                    % Legend entry for average FFT plot does not typically include (RMSE) or (DIs) suffix, usually just state name
                    h_h_avg = plot(axAvgFinal, freq_axis_fft_modal, mean(Y_avg_h_for_plot, 2), ...
                    'Color', colors_plot{1}, 'LineWidth', 2, ...
                    'DisplayName', sprintf('%s (Avg  )', all_states_avg_data(healthy_struct_idx).prefix_char));
                    plot_handles_final_avg(end+1) = h_h_avg;
                    legend_entries_final_avg{end+1} = sprintf('%s (Avg  )', all_states_avg_data(healthy_struct_idx).prefix_char);
                else
                    fprintf('  No averaged   found for Healthy state to plot overall average.\n');
                end
            else
                fprintf('  Healthy state data not found in all_states_avg_data for overall average plot.\n');
            end
            
            % Plot Damage Overall Avg
            damage_plot_counter = 0;
            for i_state_plot = 1:length(all_states_avg_data)
                current_state_data_plot = all_states_avg_data(i_state_plot);
                
                if strcmp(current_state_data_plot.prefix_char, healthy_base_prefix)
                    continue;
                end
                
                damage_plot_counter = damage_plot_counter + 1;
                prefix = current_state_data_plot.prefix_char;
                Y_avg_dmg_plot = current_state_data_plot.avg_fft_data_modal;
                
                if ~isempty(Y_avg_dmg_plot) && size(Y_avg_dmg_plot,2) > 0
                    color_idx_fft_avg = mod(damage_plot_counter, length(colors_plot)-1) + 2;
                    if color_idx_fft_avg > length(colors_plot);
                        color_idx_fft_avg = 2;
                    end
                    if color_idx_fft_avg < 2 && length(colors_plot) >1 ;
                        color_idx_fft_avg = 2;
                    end
                    
                    style_idx_dmg = mod(damage_plot_counter-1, length(damage_styles_plot)) + 1;
                    
                    % Legend entry for average FFT plot
                    label_dmg_avg = sprintf('Damage %s (Avg  )', prefix);
                    h_d_avg = plot(axAvgFinal, freq_axis_fft_modal, mean(Y_avg_dmg_plot, 2), ...
                    'Color', colors_plot{color_idx_fft_avg}, ...
                    'LineStyle', damage_styles_plot{style_idx_dmg}, ...
                    'LineWidth', 1.5, 'DisplayName', label_dmg_avg);
                    plot_handles_final_avg(end+1) = h_d_avg;
                    legend_entries_final_avg{end+1} = label_dmg_avg;
                else
                    fprintf('  No averaged   found for Damage State %s to plot overall average.\n', prefix);
                end
            end
            
            xlabel(axAvgFinal, 'Frequency (Hz)');
            ylabel(axAvgFinal, 'Overall Average FFT Magnitude');
            title(axAvgFinal, 'Overall Average Spectra (Average of Group Averages)');
            if ~isempty(plot_handles_final_avg)
                legend(plot_handles_final_avg, legend_entries_final_avg, 'Location', 'best');
            end
            if ~isempty(freq_axis_fft_modal)
                xlim(axAvgFinal, [min(freq_axis_fft_modal), max(freq_axis_fft_modal)]);
            end
            hold(axAvgFinal, 'off');
            fprintf('Overall Average FFT Spectra plot complete.\n');
        else
            fprintf('Skipping Overall Average FFT Spectra plot as plot_overall_avg_ffts is false.\n');
        end
        
        
        
        %% -------------- 10) Plot Reconstruction Examples (Averaged  ) ---------------
        % (Same as v6)
        if plot_recon_examples;
            fprintf('\n===== Plotting Reconstruction Examples (Averaged  ) =====\n');
            figReconEx = figure('Name', 'Averaged Group Reconstruction Examples', 'Color', 'w', 'Position', [150, 150, 900, 700]);
            plot_counter_ex = 0;
            num_states_to_plot = length(all_states_avg_data);
            states_plotted = 0;
            total_plots_needed = 0;
            for i=1:num_states_to_plot;
                if all_states_avg_data(i).num_groups > 0;
                    total_plots_needed = total_plots_needed + min(num_recon_examples_per_state, all_states_avg_data(i).num_groups);
                end;
            end;
            if total_plots_needed > 0;
                ncols_subplot = num_recon_examples_per_state;
                nrows_subplot = ceil(total_plots_needed / ncols_subplot);
                if nrows_subplot == 0;
                    nrows_subplot = 1;
                end;
            else nrows_subplot = 1;
                ncols_subplot = 1;
                fprintf('No   found to plot examples for.\n');
            end
            for state_idx_ex = 1:num_states_to_plot; %s.', current_state_ex.prefix_char); continue; end; end; if isempty(pred_cell_array) || pred_cell_idx > length(pred_cell_array) || isempty(pred_cell_array{pred_cell_idx}); warning('Prediction data missing for state %s plotting.', current_state_ex.prefix_char); continue; end; for i_ex = 1:length(groups_to_plot_indices); group_idx = groups_to_plot_indices(i_ex); if group_idx > size(orig_cell_array{orig_cell_idx}, 2) || group_idx > size(pred_cell_array{pred_cell_idx}, 2); continue; end; plot_counter_ex = plot_counter_ex + 1; if plot_counter_ex > nrows_subplot * ncols_subplot; break; end; subplot(nrows_subplot, ncols_subplot, plot_counter_ex); fft_orig_avg = orig_cell_array{orig_cell_idx}(:, group_idx); fft_recon_avg = pred_cell_array{pred_cell_idx}(:, group_idx); avg_cond_val = current_state_ex.avg_conditional_data(group_idx); hold on; grid on; plot(freq_axis_fft_modal, fft_orig_avg, 'b-', 'LineWidth', 1.5, 'DisplayName', 'Original Avg Group'); plot(freq_axis_fft_modal, fft_recon_avg, 'r--', 'LineWidth', 1.5, 'DisplayName', 'Recon Avg Group'); hold off; title(sprintf('State %s, Group %d (Avg %s: %.1f)', current_state_ex.prefix_char, group_idx, conditional_variable_name, avg_cond_val)); xlabel('Frequency (Hz)'); ylabel('Avg FFT Mag'); xlim([freq_axis_fft_modal(1), freq_axis_fft_modal(end)]); if plot_counter_ex == 1; legend('show', 'Location','best', 'FontSize', 7); end; end; if plot_counter_ex >= nrows_subplot * ncols_subplot; break; end; end; sgtitle('Example Reconstructions of Averaged FFT  ');
                current_state_ex = all_states_avg_data(state_idx_ex);
                if current_state_ex.num_groups == 0;
                    continue;
                end;
                states_plotted = states_plotted + 1;
                groups_to_plot_indices = unique(round(linspace(1, current_state_ex.num_groups, num_recon_examples_per_state)));
                is_healthy_state = strcmp(current_state_ex.prefix_char, healthy_base_prefix);
                pred_cell_array = {};
                orig_cell_array = {};
                pred_cell_idx = 0;
                orig_cell_idx = 0;
                Y_h_pred_orig = [];
                if is_healthy_state;
                    fprintf('  Generating/retrieving predictions for healthy   for plotting...\n');
                    if exist('all_val_predictions_orig_groups','var') && ~isempty(all_val_predictions_orig_groups) && length(all_val_indices_groups) == num_folds;
                        Y_h_pred_orig_cv = NaN(N_freq_fft, num_healthy_groups);
                        for kf=1:num_folds;
                            val_groups_k = all_val_indices_groups{kf};
                            preds_k = all_val_predictions_orig_groups{kf};
                            if ~isempty(val_groups_k) && ~isempty(preds_k) && size(preds_k,2) == length(val_groups_k);
                                Y_h_pred_orig_cv(:, val_groups_k) = preds_k;
                            end;
                        end;
                        if ~all(isnan(Y_h_pred_orig_cv(:)));
                            Y_h_pred_orig = Y_h_pred_orig_cv;
                        end;
                    end;
                    if isempty(Y_h_pred_orig);
                        fprintf('    (Using final model predictions for healthy examples)\n');
                        X_h_for_pred = zeros(input_dim_run, current_state_ex.num_groups);
                        X_h_for_pred(1:N_freq_fft, :) = current_state_ex.avg_fft_data_modal;
                        if useConditionalInput;
                            X_h_for_pred(N_freq_fft + 1, :) = current_state_ex.avg_conditional_data(:)'; end; if do_standardise && exist('mu_X_avg','var') && ~isempty(mu_X_avg) && exist('std_X_avg','var') && ~isempty(std_X_avg); X_h_for_pred_std = (X_h_for_pred - mu_X_avg) ./ std_X_avg; else X_h_for_pred_std = X_h_for_pred; end; X_h_for_pred_std(isnan(X_h_for_pred_std))=0; Y_h_pred_norm = net_final(X_h_for_pred_std); if do_standardise && exist('mu_Y_avg','var') && ~isempty(mu_Y_avg) && exist('std_Y_avg','var') && ~isempty(std_Y_avg); Y_h_pred_orig = (Y_h_pred_norm .* std_Y_avg) + mu_Y_avg; else Y_h_pred_orig = Y_h_pred_norm; end; end; pred_cell_array = {Y_h_pred_orig}; orig_cell_array = {current_state_ex.avg_fft_data_modal}; pred_cell_idx = 1; orig_cell_idx = 1; else dmg_idx_found = find(strcmp(current_state_ex.prefix_char, damage_state_prefixes(2:end))); if ~isempty(dmg_idx_found) && dmg_idx_found <= length(all_Y_dmg_avg_pred_orig_by_case); pred_cell_array = all_Y_dmg_avg_pred_orig_by_case; orig_cell_array = all_Y_dmg_avg_orig_by_case; pred_cell_idx = dmg_idx_found; orig_cell_idx = dmg_idx_found; else warning('Could not find preds for damage state %s.', current_state_ex.prefix_char); continue; end; end; if isempty(pred_cell_array) || pred_cell_idx > length(pred_cell_array) || isempty(pred_cell_array{pred_cell_idx}); warning('Prediction data missing for state %s plotting.', current_state_ex.prefix_char); continue; end; for i_ex = 1:length(groups_to_plot_indices); group_idx = groups_to_plot_indices(i_ex); if group_idx > size(orig_cell_array{orig_cell_idx}, 2) || group_idx > size(pred_cell_array{pred_cell_idx}, 2); continue; end; plot_counter_ex = plot_counter_ex + 1; if plot_counter_ex > nrows_subplot * ncols_subplot; break; end; subplot(nrows_subplot, ncols_subplot, plot_counter_ex); fft_orig_avg = orig_cell_array{orig_cell_idx}(:, group_idx); fft_recon_avg = pred_cell_array{pred_cell_idx}(:, group_idx); avg_cond_val = current_state_ex.avg_conditional_data(group_idx); hold on; grid on; plot(freq_axis_fft_modal, fft_orig_avg, 'b-', 'LineWidth', 1.5, 'DisplayName', 'Original Avg Group'); plot(freq_axis_fft_modal, fft_recon_avg, 'r--', 'LineWidth', 1.5, 'DisplayName', 'Recon Avg Group'); hold off; title(sprintf('State %s, Group %d (Avg %s: %.1f)', current_state_ex.prefix_char, group_idx, conditional_variable_name, avg_cond_val)); xlabel('Frequency (Hz)'); ylabel('Avg FFT Mag'); xlim([freq_axis_fft_modal(1), freq_axis_fft_modal(end)]); if plot_counter_ex == 1; legend('show', 'Location','best', 'FontSize', 7); end; end; if plot_counter_ex >= nrows_subplot * ncols_subplot; break; end; end; sgtitle('Example Reconstructions of Averaged FFT  ');
                        end
                        
                        %% -------------- 11) Plot Peak Frequency Difference vs Condition ---------------
                        % (Same as v6)
                        if plot_peak_freq_diff;
                            fprintf('\n===== Plotting Peak Frequency Difference vs %s =====\n', conditional_variable_name);
                            figure('Name', sprintf('Peak Freq Difference vs %s (Avg  )', conditional_variable_name), 'Color', 'w');
                            axPFD = gca;
                            hold(axPFD, 'on');
                            grid on;
                            xlabel(axPFD, sprintf('Average Group %s', conditional_variable_name));
                            ylabel(axPFD, '| Orig Peak Freq - Recon Peak Freq | (Hz)');
                            title(axPFD, sprintf('AE Recon Peak Freq Error vs %s (Avg  )', conditional_variable_name));
                            plot_handles_pfd = [];
                            legend_labels_pfd = {};
                            if exist('Y_avg_runs_orig_h','var') && ~isempty(Y_avg_runs_orig_h) && exist('C_avg_runs_h','var'); %d healthy group peak frequency differences.\n', sum(~isnan(peak_freq_diffs_h))); end
                                fprintf('  Generating predictions for ALL healthy   for peak diff plot...\n');
                                X_h_for_pred = zeros(input_dim_run, num_healthy_groups);
                                X_h_for_pred(1:N_freq_fft, :) = Y_avg_runs_orig_h;
                                if useConditionalInput;
                                    X_h_for_pred(N_freq_fft + 1, :) = C_avg_runs_h(:)'; end; if do_standardise && exist('mu_X_avg','var') && exist('std_X_avg','var'); X_h_for_pred_std = (X_h_for_pred - mu_X_avg) ./ std_X_avg; else X_h_for_pred_std = X_h_for_pred; end; X_h_for_pred_std(isnan(X_h_for_pred_std))=0; Y_h_pred_norm = net_final(X_h_for_pred_std); if do_standardise && exist('mu_Y_avg','var') && exist('std_Y_avg','var'); Y_h_pred_orig = (Y_h_pred_norm .* std_Y_avg) + mu_Y_avg; else Y_h_pred_orig = Y_h_pred_norm; end; peak_freq_diffs_h = NaN(num_healthy_groups, 1); for g = 1:num_healthy_groups; pf_orig = find_peak_frequency_interp(Y_avg_runs_orig_h(:,g), freq_axis_fft_modal); pf_recon = find_peak_frequency_interp(Y_h_pred_orig(:,g), freq_axis_fft_modal); if ~isnan(pf_orig) && ~isnan(pf_recon); peak_freq_diffs_h(g) = abs(pf_orig - pf_recon); end; end; h_pfd_h = scatter(axPFD, C_avg_runs_h, peak_freq_diffs_h, 30, colors{1}, markers{1}, 'filled', 'MarkerFaceAlpha', 0.5, 'DisplayName', 'Healthy'); plot_handles_pfd(end+1) = h_pfd_h; legend_labels_pfd{end+1} = 'Healthy  '; fprintf('Plotted %d healthy group peak frequency differences.\n', sum(~isnan(peak_freq_diffs_h))); end
                                    for dmg_idx = 1:length(all_Y_dmg_avg_orig_by_case);
                                        state_data_idx = find(strcmp({all_states_avg_data.prefix_char}, damage_state_prefixes{dmg_idx + 1}));
                                        if isempty(state_data_idx);
                                            continue;
                                        end;
                                        prefix = all_states_avg_data(state_data_idx).prefix_char;
                                        Y_avg_orig_d = all_Y_dmg_avg_orig_by_case{dmg_idx};
                                        Y_avg_pred_d = all_Y_dmg_avg_pred_orig_by_case{dmg_idx};
                                        C_avg_d = all_states_avg_data(state_data_idx).avg_conditional_data;
                                        num_dmg_groups_plot = size(Y_avg_orig_d, 2);
                                        if ~isempty(Y_avg_orig_d) && ~isempty(Y_avg_pred_d) && size(Y_avg_pred_d, 2) == num_dmg_groups_plot;
                                            peak_freq_diffs_d = NaN(num_dmg_groups_plot, 1);
                                            for g = 1:num_dmg_groups_plot;
                                                pf_orig = find_peak_frequency_interp(Y_avg_orig_d(:,g), freq_axis_fft_modal);
                                                pf_recon = find_peak_frequency_interp(Y_avg_pred_d(:,g), freq_axis_fft_modal);
                                                if ~isnan(pf_orig) && ~isnan(pf_recon);
                                                    peak_freq_diffs_d(g) = abs(pf_orig - pf_recon);
                                                end;
                                            end;
                                            color_idx = mod(dmg_idx, length(colors)-1) + 2;
                                            marker_idx = mod(dmg_idx, length(markers)-1) + 2;
                                            h_pfd_d = scatter(axPFD, C_avg_d, peak_freq_diffs_d, 40, colors{color_idx}, markers{marker_idx}, 'filled', 'MarkerFaceAlpha', 0.5, 'DisplayName', sprintf('Damage'));
                                            plot_handles_pfd(end+1) = h_pfd_d;
                                            legend_labels_pfd{end+1} = sprintf('Damage %s', prefix);
                                            fprintf('  Plotted %d Damage %s group peak frequency differences.\n', sum(~isnan(peak_freq_diffs_d)), prefix);
                                        end;
                                    end
                                    if ~isempty(plot_handles_pfd);
                                        legend(plot_handles_pfd, legend_labels_pfd, 'Location', 'best');
                                    end;
                                    hold(axPFD, 'off');
                                end
                                
                                %% -------------- 13) Plot ROC-AUC Curve (Healthy vs All Damaged) AND (Healthy vs Specific Damage) ---------------
                                fprintf('\n===== Plotting ROC-AUC Curve (Healthy vs All Damaged) =====\n');
                                overall_roc_plotted = false;
                                if exist('all_DIs', 'var') && ~isempty(all_DIs) && exist('case_boundaries', 'var') && length(case_boundaries) > 2 && size(all_DIs,1) > 1
                                    scores_roc_overall = all_DIs;
                                    labels_roc_overall = ones(length(all_DIs), 1);
                                    num_healthy_samples_in_all_DIs = case_boundaries(2);
                                    
                                    if num_healthy_samples_in_all_DIs > 0 && num_healthy_samples_in_all_DIs <= length(labels_roc_overall) % Ensure num_healthy is not greater than total
                                        labels_roc_overall(1:num_healthy_samples_in_all_DIs) = 0;
                                    else
                                        warning('ROC (Overall): Could not reliably determine healthy/damaged samples based on case_boundaries. Check data integrity.');
                                        % Decide on a behavior: skip, or proceed with caution. For now, let's try to proceed if possible.
                                        if num_healthy_samples_in_all_DIs == 0 && length(labels_roc_overall) > 0
                                            warning('ROC (Overall): No healthy samples identified by boundaries. All treated as damaged.');
                                        elseif num_healthy_samples_in_all_DIs > length(labels_roc_overall)
                                            warning('ROC (Overall): num_healthy_samples_in_all_DIs (%d) > length(labels_roc_overall) (%d). Skipping.', num_healthy_samples_in_all_DIs, length(labels_roc_overall));
                                            labels_roc_overall = []; % Prevent further processing with inconsistent labels
                                        end
                                    end
                                    
                                    if ~isempty(labels_roc_overall)
                                        num_damaged_samples_overall = sum(labels_roc_overall == 1);
                                        num_healthy_samples_overall = sum(labels_roc_overall == 0);
                                        
                                        if num_healthy_samples_overall > 0 && num_damaged_samples_overall > 0
                                            try
                                                [Xroc_ov, Yroc_ov, Troc_ov, AUC_ov, OPTROCPT_ov] = perfcurve(labels_roc_overall, scores_roc_overall, 1);
                                                
                                                % Find the optimal threshold for the overall ROC
                                                optimal_threshold_overall_DI = NaN;
                                                optimal_threshold_overall_str = '';
                                                if exist('OPTROCPT_ov','var') && ~isempty(OPTROCPT_ov) && numel(OPTROCPT_ov)==2
                                                    optimal_point_idx_ov = find(Xroc_ov == OPTROCPT_ov(1) & Yroc_ov == OPTROCPT_ov(2), 1);
                                                    if ~isempty(optimal_point_idx_ov) && optimal_point_idx_ov <= length(Troc_ov)
                                                        optimal_threshold_overall_DI = Troc_ov(optimal_point_idx_ov);
                                                        optimal_threshold_overall_str = sprintf(', DI Thr=%.2f', optimal_threshold_overall_DI);
                                                        fprintf('  Overall Optimal Point: FPR=%.3f, TPR=%.3f, DI Threshold=%.3f\n', ...
                                                        OPTROCPT_ov(1), OPTROCPT_ov(2), optimal_threshold_overall_DI);
                                                    else
                                                        fprintf('  Overall Optimal Point: FPR=%.3f, TPR=%.3f (Threshold not uniquely identified from Troc_ov)\n', ...
                                                        OPTROCPT_ov(1), OPTROCPT_ov(2));
                                                    end
                                                end
                                                
                                                figure('Name', sprintf('Overall ROC Curve (Healthy vs All Damaged) - %s DI', upper(di_type_label)), 'Color', 'w', 'Position', [200,200,700,600]);
                                                plot(Xroc_ov, Yroc_ov, 'b-', 'LineWidth', 2);
                                                hold on;
                                                h_rand_ov = plot([0 1], [0 1], 'k--');
                                                
                                                legend_entries_roc_ov = {sprintf('Overall ROC (AUC=%.3f)', AUC_ov)}; % Include AUC in main curve legend
                                                plot_handles_roc_ov = [findobj(gca,'Type','line','Color','b')];
                                                plot_handles_roc_ov(end+1) = h_rand_ov;
                                                legend_entries_roc_ov{end+1} = 'Random Classifier';
                                                
                                                if exist('OPTROCPT_ov','var') && ~isempty(OPTROCPT_ov) && numel(OPTROCPT_ov)==2
                                                    h_opt_ov = plot(OPTROCPT_ov(1), OPTROCPT_ov(2), 'ro', 'MarkerSize', 8, 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
                                                    legend_entries_roc_ov{end+1} = sprintf('Optimal Point (FPR=%.2f, TPR=%.2f%s)', OPTROCPT_ov(1), OPTROCPT_ov(2), optimal_threshold_overall_str);
                                                    plot_handles_roc_ov(end+1) = h_opt_ov;
                                                end
                                                hold off;
                                                
                                                if ~isempty(plot_handles_roc_ov)
                                                    legend(plot_handles_roc_ov, legend_entries_roc_ov, 'Location','southeast', 'FontSize', 8);
                                                end
                                                xlabel('False Positive Rate (1 - Specificity)');
                                                ylabel('True Positive Rate (Sensitivity)');
                                                title(sprintf('Overall ROC Curve (Healthy vs All Damaged States) - AUC = %.4f', AUC_ov));
                                                grid on;
                                                axis([-0.05 1.05 -0.05 1.05]);
                                                fprintf('  Overall ROC Analysis (Healthy vs All Damaged):\n');
                                                fprintf('    Number of Healthy Samples: %d\n', num_healthy_samples_overall);
                                                fprintf('    Number of Damaged Samples (All): %d\n', num_damaged_samples_overall);
                                                % AUC_ov already printed by legend construction if optimal point found
                                                overall_roc_plotted = true;
                                            catch ME_roc_ov
                                                warning('Failed to generate overall ROC curve: %s', ME_roc_ov.message);
                                            end
                                        else
                                            warning('Not enough distinct classes (healthy and damaged) for overall ROC curve. Healthy: %d, Damaged: %d.', num_healthy_samples_overall, num_damaged_samples_overall);
                                        end
                                    end % end if ~isempty(labels_roc_overall)
                                else
                                    warning('DI data (all_DIs or case_boundaries) not available or insufficient for overall ROC plot. Skipping.');
                                end
                                fprintf('\n===== Plotting Specific Damage State ROC-AUC Curves (Healthy vs Specific Damage) =====\n');
                                if exist('all_DIs', 'var') && ~isempty(all_DIs) && exist('case_boundaries', 'var') && length(case_boundaries) > 1 && size(all_DIs,1) > 1
                                    fig_specific_roc = figure('Name', sprintf('Specific ROC Curves (Healthy vs Specific Damage) - %s DI', upper(di_type_label)), 'Color', 'w', 'Position', [250,150,750,650]);
                                    ax_specific_roc = gca; % Get handle to current axes
                                    hold(ax_specific_roc, 'on');
                                    h_random_specific = plot(ax_specific_roc, [0 1], [0 1], 'k--');
                                    legend_entries_specific_roc = {'Random Classifier'};
                                    plot_handles_specific_roc = [h_random_specific];
                                    
                                    num_healthy_samples_for_specific_roc = case_boundaries(2);
                                    if num_healthy_samples_for_specific_roc == 0 || num_healthy_samples_for_specific_roc > size(all_DIs,1)
                                        warning('No healthy DIs found or invalid count (num_healthy_samples_for_specific_roc is %d). Cannot plot specific ROC curves.', num_healthy_samples_for_specific_roc);
                                    else
                                        healthy_DIs_for_specific = all_DIs(1:num_healthy_samples_for_specific_roc);
                                        
                                        % Colors for specific ROC curves
                                        roc_plot_colors = {'g', [1 0.5 0], 'r', 'b', 'c'}; % Green, Orange, Red, Blue, Cyan
                                        
                                        % --- NEW: Define the desired labels for the legend ---
                                        roc_damage_display_labels = {'A', 'B', 'C'};
                                        
                                        label_counter = 0; % Use a separate counter for the new labels
                                        
                                        for dmg_idx_in_prefixes = 2:length(damage_state_prefixes)
                                            current_dmg_prefix_char = damage_state_prefixes{dmg_idx_in_prefixes};
                                            
                                            start_idx_dmg_DIs = case_boundaries(dmg_idx_in_prefixes) + 1;
                                            end_idx_dmg_DIs   = case_boundaries(dmg_idx_in_prefixes + 1);
                                            
                                            if start_idx_dmg_DIs > end_idx_dmg_DIs || end_idx_dmg_DIs > length(all_DIs) || start_idx_dmg_DIs > length(all_DIs)
                                                fprintf('Info: No DIs found or index issue for damage state %s for specific ROC. Skipping.\n', current_dmg_prefix_char);
                                                continue;
                                            end
                                            
                                            label_counter = label_counter + 1; % Increment for each valid damage state found
                                            
                                            specific_damage_DIs = all_DIs(start_idx_dmg_DIs : end_idx_dmg_DIs);
                                            
                                            if isempty(specific_damage_DIs)
                                                fprintf('Info: No DIs available for damage state %s for specific ROC curve. Skipping.\n', current_dmg_prefix_char);
                                                continue;
                                            end
                                            
                                            current_scores_specific_roc = [healthy_DIs_for_specific; specific_damage_DIs];
                                            current_labels_specific_roc = [zeros(length(healthy_DIs_for_specific), 1); ones(length(specific_damage_DIs), 1)];
                                            
                                            if length(unique(current_labels_specific_roc)) < 2
                                                fprintf('Warning: Not enough distinct classes (0 and 1) for ROC for damage state %s. Skipping.\n', current_dmg_prefix_char);
                                                continue;
                                            end
                                            
                                            try
                                                [X_spec, Y_spec, T_spec, AUC_spec, OPT_spec] = perfcurve(current_labels_specific_roc, current_scores_specific_roc, 1);
                                                
                                                line_color_idx = mod(label_counter-1, length(roc_plot_colors)) + 1;
                                                line_color = roc_plot_colors{line_color_idx};
                                                h_current_spec_roc = plot(ax_specific_roc, X_spec, Y_spec, 'LineWidth', 2, 'Color', line_color);
                                                
                                                plot_handles_specific_roc(end+1) = h_current_spec_roc;
                                                
                                                optimal_threshold_DI_spec = NaN;
                                                optimal_threshold_spec_str = '';
                                                if exist('OPT_spec','var') && ~isempty(OPT_spec) && numel(OPT_spec)==2
                                                    optimal_point_idx_spec = find(X_spec == OPT_spec(1) & Y_spec == OPT_spec(2), 1);
                                                    if ~isempty(optimal_point_idx_spec) && optimal_point_idx_spec <= length(T_spec)
                                                        optimal_threshold_DI_spec = T_spec(optimal_point_idx_spec);
                                                        optimal_threshold_spec_str = sprintf(', Opt.Thr=%.2f', optimal_threshold_DI_spec);
                                                        fprintf('  Optimal Point for Healthy vs. %s: FPR=%.3f, TPR=%.3f, DI Threshold=%.3f\n', ...
                                                        current_dmg_prefix_char, OPT_spec(1), OPT_spec(2), optimal_threshold_DI_spec);
                                                    else
                                                        fprintf('  Optimal Point for Healthy vs. %s: FPR=%.3f, TPR=%.3f (Threshold not uniquely identified from T_spec)\n', ...
                                                        current_dmg_prefix_char, OPT_spec(1), OPT_spec(2));
                                                    end
                                                    plot(ax_specific_roc, OPT_spec(1), OPT_spec(2), 'o', 'MarkerSize', 7, 'LineWidth', 1.5, ...
                                                    'MarkerEdgeColor', line_color, 'MarkerFaceColor', line_color, 'HandleVisibility', 'off');
                                                end
                                                
                                                % --- MODIFIED: Use the manually defined label ---
                                                if label_counter <= length(roc_damage_display_labels)
                                                    display_label = roc_damage_display_labels{label_counter};
                                                else
                                                    display_label = current_dmg_prefix_char; % Fallback to original prefix
                                                end
                                                
                                                legend_entries_specific_roc{end+1} = sprintf('Healthy vs. %s (AUC=%.3f%s)', ...
                                                display_label, AUC_spec, optimal_threshold_spec_str);
                                                
                                            catch ME_spec_roc
                                                warning('Failed to generate specific ROC for %s: %s', current_dmg_prefix_char, ME_spec_roc.message);
                                            end
                                        end % end loop over damage states
                                    end % end if healthy samples exist
                                    
                                    hold(ax_specific_roc, 'off');
                                    if length(plot_handles_specific_roc) > 1
                                        legend(ax_specific_roc, plot_handles_specific_roc, legend_entries_specific_roc, 'Location','southeast', 'FontSize', 8);
                                    end
                                    xlabel(ax_specific_roc, 'False Positive Rate (1 - Specificity)');
                                    ylabel(ax_specific_roc, 'True Positive Rate (Sensitivity)');
                                    title(ax_specific_roc, sprintf('ROC Curves: Healthy vs. Specific Damage States (%s DI)', upper(di_type_label)));
                                    grid(ax_specific_roc, 'on');
                                    axis(ax_specific_roc, [-0.05 1.05 -0.05 1.05]);
                                    fprintf('Specific Damage ROC-AUC plot generation complete.\n');
                                else
                                    warning('DI data (all_DIs or case_boundaries) not available or insufficient for specific ROC plots. Skipping.');
                                    if exist('all_DIs', 'var')
                                        fprintf('  Size of all_DIs: %d x %d\n', size(all_DIs,1), size(all_DIs,2));
                                    end
                                    if exist('case_boundaries', 'var')
                                        fprintf('  case_boundaries: [%s]\n', num2str(case_boundaries));
                                    end
                                end
                                fprintf('==============================================================================\n');
                                
                                %% ---------------------- Internal Helper Functions ----------------------
                                % ***** FUNCTIONS MUST BE AT THE VERY END OF THE SCRIPT FILE *****
                                function [speed_data, success] = load_speed_data_internal(filepath)
                                    speed_data = [];
                                    success = false;
                                    try loaded_data = load(filepath);
                                        if isfield(loaded_data, 'concatenatedSpeeds');
                                            speed_data = loaded_data.concatenatedSpeeds;
                                            success = true;
                                        elseif isfield(loaded_data, 'Speeds');
                                            speed_data = loaded_data.Speeds;
                                            success = true;
                                        else vars = fieldnames(loaded_data);
                                            for v = 1:length(vars);
                                                if isnumeric(loaded_data.(vars{v})) && isvector(loaded_data.(vars{v}));
                                                    speed_data = loaded_data.(vars{v});
                                                    fprintf('  (Info: Auto-detected speed var "%s")\n', vars{v});
                                                    success = true;
                                                    break;
                                                end;
                                            end;
                                        end;
                                        if ~success || isempty(speed_data);
                                            success = false;
                                        end;
                                    catch ME;
                                        warning('Error loading speed file %s: %s', filepath, ME.message);
                                        success = false;
                                    end
                                end
                                function [temp_data, success] = load_temp_data_internal(filepath, table_var_name, temp_col_name)
                                    temp_data = [];
                                    success = false;
                                    try loaded_data = load(filepath);
                                        if isfield(loaded_data, table_var_name);
                                            data_container = loaded_data.(table_var_name);
                                            if istable(data_container) && ismember(temp_col_name, data_container.Properties.VariableNames);
                                                temp_data = data_container.(temp_col_name);
                                                if isnumeric(temp_data);
                                                    success = true;
                                                else warning('Temp Column "%s" not numeric.', temp_col_name);
                                                    temp_data = [];
                                                end;
                                            elseif isstruct(data_container) && isfield(data_container, temp_col_name);
                                                warning('Var "%s" is struct, using field "%s".', table_var_name, temp_col_name);
                                                temp_data = data_container.(temp_col_name);
                                                if isnumeric(temp_data);
                                                    success = true;
                                                else warning('Temp Field "%s" not numeric.', temp_col_name);
                                                    temp_data = [];
                                                end;
                                            else warning('Var "%s" not table/struct or column/field "%s" missing.', table_var_name, temp_col_name);
                                            end;
                                        else warning('Expected var "%s" not found.', table_var_name);
                                        end;
                                        if ~success || isempty(temp_data);
                                            success = false;
                                        end;
                                    catch ME;
                                        warning('Error loading temp file %s: %s', filepath, ME.message);
                                        success = false;
                                    end
                                end
                                function peak_freq = find_peak_frequency_interp(fft_vector, freq_axis);
                                    peak_freq = NaN;
                                    if isempty(fft_vector) || length(fft_vector) < 3;
                                        return;
                                    end;
                                    [~, peak_idx_rough] = max(fft_vector);
                                    if ~isempty(peak_idx_rough) && peak_idx_rough > 1 && peak_idx_rough < length(fft_vector);
                                        y0 = fft_vector(peak_idx_rough);
                                        y_minus_1 = fft_vector(peak_idx_rough-1);
                                        y_plus_1 = fft_vector(peak_idx_rough+1);
                                        denominator = y_minus_1 - 2*y0 + y_plus_1;
                                        if abs(denominator) > 1e-9;
                                            peak_offset_bins = 0.5 * (y_minus_1 - y_plus_1) / denominator;
                                            if abs(peak_offset_bins) <= 0.75;
                                                df = freq_axis(2) - freq_axis(1);
                                                peak_freq = freq_axis(peak_idx_rough) + peak_offset_bins * df;
                                            else peak_freq = freq_axis(peak_idx_rough);
                                            end;
                                        else peak_freq = freq_axis(peak_idx_rough);
                                        end;
                                    elseif ~isempty(peak_idx_rough);
                                        peak_freq = freq_axis(peak_idx_rough);
                                    end;
                                end
                                % ***** NO CODE WHATSOEVER AFTER THIS LINE *****
