% -----------------------------------------------------------------------
% SCRIPT: Compute and Plot FFTs, Merging “Long” Data with “_freevib” Data
% -----------------------------------------------------------------------

clear; clc; %close all;

%% ---------------------------- INPUTS ---------------------------------
data_folder = pwd; % Current folder with .mat files
save_FFTs = 'N';       % Save FFT data ('Y' or 'N')
normalize_FFT = 'N';   % Normalize FFTs before saving ('Y' or 'N')
max_freq = 50;         % Hz (Max frequency to display in plots)
num_interp_points = 250; % Ensure all FFTs have the same frequency resolution

% Natural frequency detection parameters
min_peak_height = 0.15; % Minimum peak height (fraction of max)
min_peak_distance = 2;  % Minimum distance between peaks (Hz)
min_freq_threshold = 3; % Minimum frequency to consider (Hz)
max_peaks = 5;          % Maximum number of natural frequencies to identify

% We define the "long" sensors (no _freevib) and “_freevib” sensors.
% We'll end up combining them into the non-_freevib sensor name.
bridgeDeckSensors_base = {'A2148', 'A2146_18A', 'UAa1311_19A'};
%bridgePierSensors_base = {'UAa1308_19A', 'UAa1312_19A', 'UAa1314_19A', 'A2149', 'A2147'};
allSensors_base = [bridgeDeckSensors_base];%, bridgePierSensors_base];

% If your "freevib" sensors match the base name + "_freevib", 
% we do not need a separate list. We'll discover them automatically.

% Define locations for each base sensor
sensorLocations = struct( ...
    'A2148',       'Quarter Span', ...
    'A2146_18A',   'Midspan', ...
    'UAa1311_19A', 'Quarter Span', ...
    'UAa1308_19A', 'Pier', ...
    'UAa1312_19A', 'Pier', ...
    'UAa1314_19A', 'Pier', ...
    'A2149',       'Pier', ...
    'A2147',       'Pier');

%% ---------------------- Load .mat Files ------------------------------
mat_files = dir(fullfile(data_folder, '*.mat'));
if isempty(mat_files)
    error('No .mat files found in the specified folder.');
end

% We store all data in a single struct: combined_data.(sensorName) = cell array of runs
combined_data = struct();

time_reference = [];  % We will infer the sampling rate from the first valid “Time” we find

for file_idx = 1:length(mat_files)
    file_name = mat_files(file_idx).name;
    disp(['Loading file: ', file_name]);
    
    % Load data
    file_path = fullfile(data_folder, file_name);
    data = load(file_path);

    if ~isfield(data, 'combinedLongData')
        warning(['No "combinedLongData" found in file: ', file_name]);
        continue;
    end

    combinedLongData = data.combinedLongData;
    num_runs = numel(combinedLongData);

    for run_idx = 1:num_runs
        run_data = combinedLongData(run_idx);

        % Attempt to set time_reference if not set yet
        if isempty(time_reference) && isfield(run_data, 'Time')
            time_reference = run_data.Time;
        end

        % For each field in run_data (besides Time), store signals
        sensor_fields = fieldnames(run_data);
        for sf = 1:length(sensor_fields)
            this_field = sensor_fields{sf};

            % Skip 'Time'
            if strcmpi(this_field,'Time'), continue; end

            % If not numeric or empty, skip
            if ~isnumeric(run_data.(this_field)) || isempty(run_data.(this_field))
                continue;
            end

            % We add to combined_data.(this_field)
            if ~isfield(combined_data, this_field)
                combined_data.(this_field) = {};
            end
            combined_data.(this_field){end+1} = run_data.(this_field);
        end
    end
end

% Check that we have a valid time reference
if isempty(time_reference) || length(time_reference) < 2
    error('No valid Time data found in any file. Cannot compute FFT.');
end

dt = mean(diff(time_reference));
sampling_rate = 1 / dt;
fprintf('Estimated Sampling Rate: %.2f Hz\n', sampling_rate);

%% ------------------- Combine “_freevib” with “long” -------------------
% Instead of concatenating the *cells* (which doubled the run count),
% we concatenate the *signals inside each cell* so each run stays on one row
for i = 1:numel(allSensors_base)
    baseName    = allSensors_base{i};
    freevibName = [baseName, '_freevib'];

    hasLong    = isfield(combined_data, baseName);
    hasFreeVib = isfield(combined_data, freevibName);

    % --- nothing to merge? skip ---
    if ~hasLong && ~hasFreeVib,  continue;  end

    if ~hasLong       % we have only _freevib → rename field and carry on
        warning('No "%s" field found – using "%s" data only', baseName, freevibName);
        combined_data.(baseName) = combined_data.(freevibName);
        combined_data  = rmfield(combined_data, freevibName);
        continue
    end

    % At this point we have the *long* data for sure.
    longRuns = combined_data.(baseName);

    if ~hasFreeVib         % nothing extra to append
        continue
    end

    freeRuns = combined_data.(freevibName);
    nLong    = numel(longRuns);
    nFree    = numel(freeRuns);
    nRuns    = max(nLong, nFree);

    mergedRuns = cell(1, nRuns);

    for r = 1:nRuns
        sig = [];

        % long part
        if r <= nLong && ~isempty(longRuns{r})
            sig = longRuns{r}(:);      % column-vector just in case
        end

        % append free-vib part
        if r <= nFree && ~isempty(freeRuns{r})
            if isempty(sig)
                sig = freeRuns{r}(:);
            else
                sig = [sig; freeRuns{r}(:)];   % <-- append end-to-end
            end
        end

        if isempty(sig)
            warning('Run %d of sensor %s has no data in either long or _freevib', r, baseName);
        end
        mergedRuns{r} = sig;
    end

    combined_data.(baseName) = mergedRuns;

    % remove the separate _freevib field so it isn’t processed again
    combined_data = rmfield(combined_data, freevibName);
    fprintf('Merged %s with %s → %d runs (long+freevib in each row)\n', ...
            baseName, freevibName, nRuns);
end

% After this step, each base sensor name's cell array contains both the “long” 
% data and the “_freevib” data (if it existed). The _freevib fields have been removed.

%% -------------------- Prepare for FFT Computation --------------------
common_freq_axis = linspace(0, max_freq, num_interp_points);
colors = lines(10)*0.7;

FFT_Data = struct();  % We'll store final results here

for i = 1:length(allSensors_base)
    sensor_name = allSensors_base{i};

    % Check if the sensor exists after merging
    if ~isfield(combined_data, sensor_name) || isempty(combined_data.(sensor_name))
        warning(['No data available for sensor ', sensor_name, '. Skipping.']);
        continue;
    end

    sensor_location = 'Unknown';
    if isfield(sensorLocations, sensor_name)
        sensor_location = sensorLocations.(sensor_name);
    end

    disp(['Computing FFT for ', sensor_name, ' (', sensor_location, ')']);

    figure('Name', sensor_name, 'NumberTitle', 'off');
    hold on; grid on;
    title(['FFT of ', sensor_name, ' - Merged Long + Freevib'], 'Interpreter','none');
    xlabel('Frequency (Hz)'); ylabel('Amplitude');
    xlim([0, max_freq]);

    collected_FFTs = [];
    sensor_runs = combined_data.(sensor_name);

    for run_idx = 1:length(sensor_runs)
        signal = sensor_runs{run_idx};
        if isempty(signal) || ~isnumeric(signal)
            warning(['Skipping run #', num2str(run_idx), ' for sensor ', sensor_name, ' due to invalid data']);
            continue;
        end

        num_samples = length(signal);
        Y = fft(signal);
        P2 = abs(Y/num_samples);
        P1 = P2(1:floor(num_samples/2)+1);
        P1(2:end-1) = 2*P1(2:end-1);

        freqs = sampling_rate*(0:floor(num_samples/2))/num_samples;

        % Normalize if requested
        if strcmp(normalize_FFT,'Y') && max(P1)>0
            P1 = P1 / max(P1);
        end

        % Interpolate onto common freq axis
        P1_interp = interp1(freqs, P1, common_freq_axis, 'linear', 'extrap');
        collected_FFTs = [collected_FFTs; P1_interp];

        plot(common_freq_axis, P1_interp, 'Color', [colors(mod(run_idx, size(colors,1))+1,:), 0.3], ...
             'HandleVisibility','off');
    end

    if ~isempty(collected_FFTs)
        avg_fft = mean(collected_FFTs,1,'omitnan');
        plot(common_freq_axis, avg_fft, 'r-', 'LineWidth',2.5, 'DisplayName','Average FFT');

        % Peak detection (Natural frequencies)
        valid_idx = find(common_freq_axis >= min_freq_threshold);
        valid_freq = common_freq_axis(valid_idx);
        valid_fft  = avg_fft(valid_idx);

        if ~isempty(valid_idx)
            [peak_vals, peak_locs] = findpeaks(valid_fft, valid_freq, ...
                'MinPeakHeight', min_peak_height*max(valid_fft), ...
                'MinPeakDistance', min_peak_distance);

            [peak_vals, sort_idx] = sort(peak_vals,'descend');
            peak_locs = peak_locs(sort_idx);

            if length(peak_locs)>max_peaks
                peak_locs = peak_locs(1:max_peaks);
                peak_vals = peak_vals(1:max_peaks);
            end

            % Mark them
            for k = 1:length(peak_locs)
                xline(peak_locs(k), 'k--', ...
                    ['Mode ', num2str(k), ': ', num2str(peak_locs(k), '%.2f'),' Hz'], ...
                    'LabelHorizontalAlignment','left','LabelVerticalAlignment','middle', ...
                    'FontWeight','bold');
                plot(peak_locs(k), peak_vals(k), 'ro', 'MarkerSize',8, 'MarkerFaceColor','r');
            end

            FFT_Data.(sensor_name).Natural_Frequencies = peak_locs;
            FFT_Data.(sensor_name).Peak_Amplitudes     = peak_vals;
            disp(['Identified ', num2str(length(peak_locs)), ' natural freqs for ', sensor_name]);

        else
            disp(['No valid peaks found for sensor ', sensor_name]);
            FFT_Data.(sensor_name).Natural_Frequencies = [];
            FFT_Data.(sensor_name).Peak_Amplitudes     = [];
        end
        legend('show','Location','best');
    else
        warning(['No valid runs to average for sensor ', sensor_name]);
        avg_fft = [];
    end

    FFT_Data.(sensor_name).FFT = collected_FFTs;
    FFT_Data.(sensor_name).Avg_FFT = avg_fft;
    FFT_Data.(sensor_name).Frequency_Axis = common_freq_axis;

    if strcmp(save_FFTs,'Y')
        savefig(fullfile(data_folder, ['FFT_Combined_', sensor_name, '.fig']));
    end
end

%% --------------- Create Summary Table of Natural Frequencies ---------------
sensor_names = fieldnames(FFT_Data);
all_modes = 0;
for i = 1:length(sensor_names)
    if isfield(FFT_Data.(sensor_names{i}),'Natural_Frequencies')
        nm = length(FFT_Data.(sensor_names{i}).Natural_Frequencies);
        if nm>all_modes, all_modes = nm; end
    end
end

table_data = cell(length(sensor_names), all_modes+1);
for i = 1:length(sensor_names)
    table_data{i,1} = sensor_names{i};
    if isfield(FFT_Data.(sensor_names{i}), 'Natural_Frequencies')
        freqs = FFT_Data.(sensor_names{i}).Natural_Frequencies;
        for j = 1:length(freqs)
            table_data{i,j+1} = freqs(j);
        end
    end
end

col_names = cell(1,all_modes+1);
col_names{1} = 'Sensor';
for k = 1:all_modes
    col_names{k+1} = ['Mode ', num2str(k),' (Hz)'];
end

freq_table = cell2table(table_data,'VariableNames',col_names);
disp('======== Natural Frequencies Summary (Hz) ========');
disp(freq_table);

if strcmp(save_FFTs,'Y')
    writetable(freq_table, fullfile(data_folder, 'Natural_Frequencies_Summary.csv'));
    save(fullfile(data_folder, 'A001_FreeVib_Combined_FFT_Data.mat'), 'FFT_Data');
    disp('All FFT data & summary saved.');
end

disp('All files processed. Merged data for long + freevib sensors.');
