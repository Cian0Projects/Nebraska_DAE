clear; clc; close all;

%% ---------------------------- INPUTS ---------------------------------
data_folder = 'C:\Users\ciant\OneDrive\Documents\MATLAB\Nebraska\Combining Data\Day 2 Healthy State\Healthy_30mph\FFT_Long_Veh'; % Update path
save_FFTs = 'Y';      % Save FFT data ('Y' or 'N')
normalize_FFT = 'Y';  % Normalize FFTs before saving ('Y' or 'N')
max_freq = 50;        % Hz (Max frequency to display in plots)
num_interp_points = 100; % Ensure all FFTs have the same frequency resolution

% Define sensors of interest and their locations
vehicleSensors = {'A3021_24A', 'A3031_24A', 'A3030_24A', 'A3025_24A', 'A3029_24A'};
allSensors = [vehicleSensors];

sensorLocations = struct( ...
    'A3021_24A', 'Front Axle', ...
    'A3031_24A', 'Rear Axle', ...
    'A3030_24A', 'Centre of Gravity', ...
    'A3025_24A', 'Rear Suspension', ...
    'A3029_24A', 'Front Suspension');

%% ---------------------- Load and Organize Data -----------------------
mat_files = dir(fullfile(data_folder, '*.mat'));

if isempty(mat_files)
    error('No .mat files found in the specified folder.');
end

% We'll store each run's data for each sensor in a cell array
combined_data = struct();

for file_idx = 1:length(mat_files)
    file_name = mat_files(file_idx).name;
    disp(['Loading file: ', file_name]);
    
    % Load .mat file
    file_path = fullfile(data_folder, file_name);
    data = load(file_path);

    % Check if `combinedVehicleLongData` exists
    if ~isfield(data, 'combinedVehicleLongData')
        warning(['No "combinedVehicleLongData" found in file: ', file_name]);
        continue;
    end

    combinedVehicleLongData = data.combinedVehicleLongData;
    num_runs = numel(combinedVehicleLongData);

    % Loop through runs in this file
    for run_idx = 1:num_runs
        run_data = combinedVehicleLongData(run_idx);

        % Save Time reference from the first valid run
        if ~isfield(combined_data, 'Time') && isfield(run_data, 'Time')
            combined_data.Time = run_data.Time;  
        end

        % Loop over each sensor of interest
        for i = 1:length(allSensors)
            sensor_name = allSensors{i};
            if isfield(run_data, sensor_name)
                % Initialize as cell array if first time
                if ~isfield(combined_data, sensor_name)
                    combined_data.(sensor_name) = {};
                end
                % Store this run's data as a new cell entry
                combined_data.(sensor_name){end+1} = run_data.(sensor_name);
            end
        end
    end
end

% Compute time step and sampling rate using the first valid time vector
dt = mean(diff(combined_data.Time));
sampling_rate = 1 / dt;
disp(['Estimated Sampling Rate: ', num2str(sampling_rate), ' Hz']);

%% ---------------------- FFT Setup & Loop -----------------------------
common_freq_axis = linspace(0, max_freq, num_interp_points); % Standardized freq axis
colors = lines(10) * 0.7;  % Subdued color set for multiple runs

for i = 1:length(allSensors)
    sensor_name = allSensors{i};
    
    % If no data for this sensor, skip
    if ~isfield(combined_data, sensor_name) || isempty(combined_data.(sensor_name))
        warning(['No data available for sensor ', sensor_name, '. Skipping.']);
        continue;
    end

    sensor_location = sensorLocations.(sensor_name);
    disp(['Computing FFT for ', sensor_name, ' (', sensor_location, ')']);

    % Prepare figure
    figure('Name', sensor_name, 'NumberTitle', 'off'); 
    hold on; grid on;
    title(['FFT of ', sensor_name, ' (', sensor_location, ') - All Runs'], 'Interpreter', 'none');
    xlabel('Frequency (Hz)');
    ylabel('Amplitude');
    xlim([0, max_freq]);

    % Collect individual FFTs for averaging
    collected_FFTs = [];

    % Get total number of runs
    n_runs = numel(combined_data.(sensor_name));

    % ---------- Plot Individual Runs in the Background -------------
    for run_idx = 1:n_runs
        signal = combined_data.(sensor_name){run_idx};

        % Skip if empty or invalid
        if isempty(signal) || ~isnumeric(signal)
            warning(['Skipping Run ', num2str(run_idx), ' due to missing/invalid data for ', sensor_name]);
            continue;
        end

        % Compute single-sided FFT
        num_samples = length(signal);
        Y_run = fft(signal);
        P2_run = abs(Y_run / num_samples);
        P1_run = P2_run(1:floor(num_samples/2)+1);
        P1_run(2:end-1) = 2 .* P1_run(2:end-1);

        % Frequency vector for this run
        f_run = sampling_rate * (0:(num_samples/2)) / num_samples;

        % Normalize if requested
        if strcmp(normalize_FFT, 'Y') && max(P1_run, [], 'omitnan') > 0
            P1_run = P1_run / max(P1_run, [], 'omitnan');
        end

        % Interpolate onto the common frequency axis
        P1_run_interp = interp1(f_run, P1_run, common_freq_axis, 'linear', 'extrap');

        % Add to the collected array for averaging
        collected_FFTs = [collected_FFTs; P1_run_interp];

        % Plot this run's FFT with low opacity
        plot(common_freq_axis, P1_run_interp, ...
             'Color', [colors(mod(run_idx-1, size(colors,1)) + 1, :), 0.3], ...
             'HandleVisibility', 'off');  
    end

    % ---------- Plot Average FFT on Top -----------
    if ~isempty(collected_FFTs)
        % Average across runs (row-wise mean)
        avg_fft = mean(collected_FFTs, 1, 'omitnan');
        
        % Plot the average in bold
        plot(common_freq_axis, avg_fft, 'r', 'LineWidth', 2.5, 'DisplayName', 'Average FFT');

        % Identify & mark natural frequency (above 3 Hz)
        valid_indices = find(common_freq_axis > 3);
        if ~isempty(valid_indices)
            [~, max_idx] = max(avg_fft(valid_indices));
            natural_frequency = common_freq_axis(valid_indices(max_idx));

            xline(natural_frequency, 'k--', ...
                [' Natural Freq: ', num2str(natural_frequency, '%.2f'), ' Hz'], ...
                'LabelHorizontalAlignment', 'left', ...
                'LabelVerticalAlignment', 'middle', ...
                'FontWeight', 'bold');
        end
        legend('show', 'Location', 'best');
    else
        warning(['No valid runs found for sensor ', sensor_name, '.']);
    end

    % Save figure if required
    if strcmp(save_FFTs, 'Y')
        savefig(fullfile(data_folder, ['FFT_', sensor_name, '_Combined_AllRuns.fig']));
    end
end

disp('✅✅✅ All files processed and combined successfully! ✅✅✅');
