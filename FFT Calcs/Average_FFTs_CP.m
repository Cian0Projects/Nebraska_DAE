close all; clear; clc;

%% ---------------------- User Config -------------------------
% --- File Settings ---
fileBaseName = 'A002_AllVehicle_Long_'; % Base name of your files
fileIndices  = 1:4; % Indices of the files to process (e.g., 1 to 4)
outputDataFilename = 'A002_Average_FFT_Data_Combined.mat'; % File to save average data

% --- Processing Settings ---
save_Avg_Figure = 'Y';        % Save final average figure? ('Y' or 'N')
normalize_FFT = 'Y';        % Normalize SINGLE-RUN FFTs before averaging? ('Y' or 'N')
max_freq      = 25;         % Maximum frequency shown in plot
num_interp_points = 500;    % for interpolation onto common freq axis

% --- Vehicle/axle parameters ---
mu_f = 360.0;      % Unsprung mass
ks_f = 44.0e4;     % Suspension stiffness
cs_f = 12000;      % Suspension damping
kt_f = 2.5e6;      % Tire stiffness

%% -------- Initialization for Aggregated Data Across Files -------
common_freq_axis = linspace(0, max_freq, num_interp_points);
allFFTs_CP = [];  % Store ALL CP FFTs from ALL runs across ALL files
allFFTs_Ax = [];  % Store ALL Axle FFTs from ALL runs across ALL files
Fs = [];          % Sampling frequency (determined from first file)
dt = [];          % Time step (determined from first file)
totalProcessedRuns = 0;
totalSkippedRuns = 0;

%% ------------------- OUTER FILE LOOP -------------------------
fprintf('Starting processing...\n');
for fIdx = 1:length(fileIndices)
    fileNum = fileIndices(fIdx);
    currentFilename = sprintf('%s%d.mat', fileBaseName, fileNum);

    fprintf('--- Loading File: %s ---\n', currentFilename);

    if ~exist(currentFilename, 'file')
        warning('File not found: %s. Skipping this file.', currentFilename);
        continue; % Skip to the next file
    end

    % Load data from the current file
    try
        loadedData = load(currentFilename, 'combinedVehicleLongData');
        if ~isfield(loadedData, 'combinedVehicleLongData') || isempty(loadedData.combinedVehicleLongData)
             warning('Variable ''combinedVehicleLongData'' not found or empty in %s. Skipping.', currentFilename);
             continue;
        end
        combinedVehicleLongData = loadedData.combinedVehicleLongData; % Assign to workspace variable
    catch ME
        warning('Error loading %s: %s. Skipping this file.', currentFilename, ME.message);
        continue; % Skip to the next file
    end

    numRuns = numel(combinedVehicleLongData);
    fprintf(' File contains %d runs. Processing...\n', numRuns);

    % --- Determine dt and Fs ONCE from the first valid run/file ---
    if isempty(dt) % Only determine if not already set
        temp_dt = [];
        for runCheck = 1:numRuns % Find first run with valid time data
             if isfield(combinedVehicleLongData(runCheck), 'Time') && length(combinedVehicleLongData(runCheck).Time) > 1
                 temp_dt = mean(diff(combinedVehicleLongData(runCheck).Time));
                 if ~isnan(temp_dt) && temp_dt > 0
                     dt = temp_dt;
                     Fs = 1/dt;
                     fprintf(' Determined Time Step dt = %.6f s (Fs = %.2f Hz) from run %d in %s.\n', dt, Fs, runCheck, currentFilename);
                     break; % Found valid dt, exit check loop
                 end
             end
        end
         if isempty(dt)
            warning('Could not determine a valid time step dt from file %s. Skipping file.', currentFilename);
            continue; % Skip to next file if dt cannot be determined
         end
    else % If dt is already set, check for consistency (optional but recommended)
         temp_dt_check = [];
         if isfield(combinedVehicleLongData(1), 'Time') && length(combinedVehicleLongData(1).Time) > 1
             temp_dt_check = mean(diff(combinedVehicleLongData(1).Time));
             if ~isnan(temp_dt_check) && abs(temp_dt_check - dt) > 1e-9 % Check if dt is significantly different
                 warning('Time step in %s (%.6f) differs from previously determined dt (%.6f). Continuing with previous dt, but results may be affected.', currentFilename, temp_dt_check, dt);
                 % You might choose to error out here instead:
                 % error('Inconsistent time step dt across files.');
             end
         end
    end
    % --- END dt/Fs determination ---


    %% ------------------- INNER RUN LOOP (within current file) -------------------------
    for i = 1:numRuns
        fprintf('  Run %d (File %d): ', i, fileNum);

        % ---- Check and Extract signals for run i ----
        if ~isfield(combinedVehicleLongData(i), 'A3021_24A') || isempty(combinedVehicleLongData(i).A3021_24A)
            fprintf('Skipping run %d (File %d), missing A3021_24A\n', i, fileNum);
            totalSkippedRuns = totalSkippedRuns + 1;
            continue;
        end
         if ~isfield(combinedVehicleLongData(i), 'A3029_24A') || isempty(combinedVehicleLongData(i).A3029_24A)
            fprintf('Skipping run %d (File %d), missing A3029_24A\n', i, fileNum);
            totalSkippedRuns = totalSkippedRuns + 1;
            continue;
        end

        a_ax_f  = combinedVehicleLongData(i).A3021_24A(:)';  % front axle (raw)
        a_veh_f = combinedVehicleLongData(i).A3029_24A(:)';  % front suspension
        N = length(a_ax_f);

        if N < 2 % Need at least 2 points for gradient
             fprintf('Skipping run %d (File %d), insufficient data points (%d)\n', i, fileNum, N);
             totalSkippedRuns = totalSkippedRuns + 1;
             continue;
        end

        % Check data length consistency (optional but good practice)
        if length(a_veh_f) ~= N
            fprintf('Warning: Run %d (File %d) has inconsistent lengths for Axle (%d) and Suspension (%d). Skipping run.\n', i, fileNum, N, length(a_veh_f));
            totalSkippedRuns = totalSkippedRuns + 1;
            continue;
        end

        % Get time vector (Use calculated time based on consistent dt)
        t = (0:N-1)*dt;

        fprintf('Calculating derivatives... ');
        % -- Derivatives (using gradient)
        da_ax_f   = gradient(a_ax_f, dt);
        d2a_ax_f  = gradient(da_ax_f, dt);
        da_veh_f  = gradient(a_veh_f, dt);

        fprintf('Computing CP... ');
        % -- Compute CP
        a_cp_f = a_ax_f ...
               + (mu_f/kt_f).*d2a_ax_f ...
               + (cs_f/kt_f).*(da_ax_f - da_veh_f) ...
               + (ks_f/kt_f).*(a_ax_f - a_veh_f);

        % -----------------------------------------------------
        %      1) Single-sided FFT of CP signal (for run i)
        % -----------------------------------------------------
        fprintf('CP FFT... ');
        L_cp = length(a_cp_f);
        Y_cp = fft(a_cp_f);
        P2_cp = abs(Y_cp / L_cp);
        P1_cp = P2_cp(1 : floor(L_cp/2) + 1);
        P1_cp(2:end-1) = 2 .* P1_cp(2:end-1);
        f_cp = Fs * (0:floor(L_cp/2)) / L_cp;

        % Optional normalization (per run)
        maxP1_cp = max(P1_cp);
        if strcmpi(normalize_FFT,'Y') && maxP1_cp > 0
            P1_cp = P1_cp / maxP1_cp;
        end

        % Interpolate onto common freq axis
        P1_cp_interp = interp1(f_cp, P1_cp, common_freq_axis, 'linear', 0); % Fill extrapolation with 0
         if any(isnan(P1_cp_interp)) % Check for NaNs after interpolation
             fprintf('NaN found in CP FFT interp. Skipping run %d (File %d).\n', i, fileNum);
             totalSkippedRuns = totalSkippedRuns + 1;
             continue; % Skip this run
         end
        % Collect for averaging (Append to the GLOBAL list)
        allFFTs_CP = [allFFTs_CP; P1_cp_interp]; % Append row

        % -----------------------------------------------------
        %  2) Single-sided FFT of raw Axle signal (for run i)
        % -----------------------------------------------------
        fprintf('Axle FFT... ');
        L_ax = length(a_ax_f); % Use original axle signal length
        Y_ax = fft(a_ax_f);
        P2_ax = abs(Y_ax / L_ax);
        P1_ax = P2_ax(1 : floor(L_ax/2) + 1);
        P1_ax(2:end-1) = 2 .* P1_ax(2:end-1);
        f_ax = Fs * (0:floor(L_ax/2)) / L_ax;

        % Optional normalization (per run) - applied same way as CP
        maxP1_ax = max(P1_ax);
         if strcmpi(normalize_FFT,'Y') && maxP1_ax > 0
            P1_ax = P1_ax / maxP1_ax;
        end

        % Interpolate onto common freq axis
        P1_ax_interp = interp1(f_ax, P1_ax, common_freq_axis, 'linear', 0); % Fill extrapolation with 0
        if any(isnan(P1_ax_interp)) % Check for NaNs after interpolation
             fprintf('NaN found in Axle FFT interp. Skipping run %d (File %d).\n', i, fileNum);
             % Need to remove the corresponding CP FFT added just before if skipping here
             if size(allFFTs_CP,1) == size(allFFTs_Ax,1) + 1
                allFFTs_CP(end,:) = []; % Remove last added CP entry
                fprintf(' Removed corresponding CP FFT entry.\n');
             end
             totalSkippedRuns = totalSkippedRuns + 1;
             continue; % Skip this run
         end
        % Collect for averaging (Append to the GLOBAL list)
        allFFTs_Ax = [allFFTs_Ax; P1_ax_interp]; % Append row

        fprintf('Calculations Done.\n');
        totalProcessedRuns = totalProcessedRuns + 1;

    end % End of INNER RUN LOOP

    clear combinedVehicleLongData loadedData; % Clear data for the current file

end % End of OUTER FILE LOOP

%% ------------- Post-Processing: Calculate, Plot & Save Overall Averages -----------
fprintf('\n--- Finished processing all files ---\n');
fprintf(' Total Runs Processed Successfully: %d\n', totalProcessedRuns);
fprintf(' Total Runs Skipped: %d\n', totalSkippedRuns);

% Check if any valid FFT data was collected across all files
if totalProcessedRuns > 0 && ~isempty(allFFTs_CP) && ~isempty(allFFTs_Ax)
    fprintf('\nCalculating and plotting final average FFTs across all runs/files...\n');

    % Calculate Averages across ALL collected runs
    avgFFT_CP = mean(allFFTs_CP, 1, 'omitnan');
    avgFFT_Ax = mean(allFFTs_Ax, 1, 'omitnan');

    % Create Figure for Overall Averages
    figAvg = figure('Name','Overall_Average_FFTs_All_Files','NumberTitle','off', 'Color', 'w', 'Position', [200, 150, 900, 600]);
    hold on; grid on;

    % Set descriptive title based on normalization setting
    avg_title = sprintf('Overall Average FFTs (%d Runs): CP vs Raw Axle', totalProcessedRuns);
    avg_ylabel = 'Overall Average Amplitude';
    if strcmpi(normalize_FFT,'Y')
         avg_title = [avg_title ' (Based on Per-Run Normalization)'];
         avg_ylabel = [avg_ylabel ' (Normalized Per Run)'];
    end
    title(avg_title);
    xlabel('Frequency [Hz]');
    ylabel(avg_ylabel);
    xlim([0, max_freq]); % Use the max_freq defined earlier

    % Plot Averages Boldly
    plot(common_freq_axis, avgFFT_Ax, 'b', 'LineWidth', 2.5, ...
         'DisplayName','Overall Average Axle FFT');
    plot(common_freq_axis, avgFFT_CP, 'r', 'LineWidth', 2.5, ...
         'DisplayName','Overall Average CP FFT');

    legend('Location','best');
    hold off;

    % Save the combined average figure if requested
    if strcmpi(save_Avg_Figure,'Y')
        save_figure_filename = 'Overall_Average_Axle_vs_CP_FFT.fig';
        savefig(figAvg, save_figure_filename);
        fprintf('Saved combined average FFT plot to: %s\n', save_figure_filename);
        try % Also save as PNG for easier viewing
             saveas(figAvg, strrep(save_figure_filename,'.fig','.png'));
        catch ME_png
            warning('Could not save figure as PNG: %s', ME_png.message)
        end
    end

    % --- Save Average Data to .mat file ---
    fprintf('Saving average FFT data to: %s\n', outputDataFilename);
    try
        savedData.Description = sprintf('Average FFT data from files %s%d.mat to %s%d.mat. Based on %d processed runs.', fileBaseName, fileIndices(1), fileBaseName, fileIndices(end), totalProcessedRuns);
        savedData.FrequencyHz       = common_freq_axis;
        savedData.AverageFFT_CP_Healthy     = avgFFT_CP;
        savedData.AverageFFT_Axle_Healthy   = avgFFT_Ax;
        savedData.NormalizationUsed = normalize_FFT; % Store how averages were computed
        savedData.MaxFrequencyHz    = max_freq;
        savedData.NumInterpolationPoints = num_interp_points;
        savedData.Fs_Hz             = Fs; % Store sampling frequency used

        save(outputDataFilename, '-struct', 'savedData');
        % '-struct' saves the fields of the structure as individual variables in the .mat file
        fprintf('Successfully saved average data.\n');
    catch ME_save
        warning('Error saving average data to %s: %s\n', outputDataFilename, ME_save.message);
    end

% Handle cases where data might be missing for one or both signals
elseif totalProcessedRuns == 0
     warning('No runs were processed successfully across any files. Cannot calculate or plot averages.');
elseif isempty(allFFTs_CP) && isempty(allFFTs_Ax)
     warning('No valid FFTs were collected for EITHER CP or Axle across all runs/files. Cannot plot or save average.');
elseif isempty(allFFTs_CP)
     warning('No valid CP FFTs were collected across all runs/files. Only Axle average will be plotted and saved.');
     if ~isempty(allFFTs_Ax)
        avgFFT_Ax = mean(allFFTs_Ax, 1, 'omitnan');
        figAx = figure('Name','Overall_Average_FFTs_AxleOnly','NumberTitle','off', 'Color', 'w');
        plot(common_freq_axis, avgFFT_Ax, 'b', 'LineWidth', 2); grid on;
        title(sprintf('Overall Average Axle FFT (%d Runs) - CP Data Missing', totalProcessedRuns));
        xlabel('Frequency [Hz]'); ylabel('Amplitude'); xlim([0, max_freq]); legend('Average Axle FFT');
        % Save Axle Data only
         fprintf('Saving average Axle FFT data to: %s\n', outputDataFilename);
         try
            savedData.Description = sprintf('Average Axle FFT data (CP missing) from files %s%d.mat to %s%d.mat. Based on %d processed runs.', fileBaseName, fileIndices(1), fileBaseName, fileIndices(end), totalProcessedRuns);
            savedData.FrequencyHz       = common_freq_axis;
            savedData.AverageFFT_CP_Healthy     = []; % Indicate CP is missing
            savedData.AverageFFT_Axle_Healthy   = avgFFT_Ax;
            savedData.NormalizationUsed = normalize_FFT;
            savedData.MaxFrequencyHz    = max_freq;
            savedData.NumInterpolationPoints = num_interp_points;
            savedData.Fs_Hz             = Fs;
             save(outputDataFilename, '-struct', 'savedData');
             fprintf('Successfully saved average Axle data.\n');
         catch ME_save
             warning('Error saving average Axle data to %s: %s\n', outputDataFilename, ME_save.message);
         end
     end
elseif isempty(allFFTs_Ax)
     warning('No valid Axle FFTs were collected across all runs/files. Only CP average will be plotted and saved.');
      if ~isempty(allFFTs_CP)
        avgFFT_CP = mean(allFFTs_CP, 1, 'omitnan');
        figCP = figure('Name','Overall_Average_FFTs_CPOnly','NumberTitle','off', 'Color', 'w');
        plot(common_freq_axis, avgFFT_CP, 'r', 'LineWidth', 2); grid on;
        title(sprintf('Overall Average CP FFT (%d Runs) - Axle Data Missing', totalProcessedRuns));
        xlabel('Frequency [Hz]'); ylabel('Amplitude'); xlim([0, max_freq]); legend('Average CP FFT');
        % Save CP Data only
         fprintf('Saving average CP FFT data to: %s\n', outputDataFilename);
         try
            savedData.Description = sprintf('Average CP FFT data (Axle missing) from files %s%d.mat to %s%d.mat. Based on %d processed runs.', fileBaseName, fileIndices(1), fileBaseName, fileIndices(end), totalProcessedRuns);
            savedData.FrequencyHz       = common_freq_axis;
            savedData.AverageFFT_CP_Healthy     = avgFFT_CP;
            savedData.AverageFFT_Axle_Healthy   = []; % Indicate Axle is missing
            savedData.NormalizationUsed = normalize_FFT;
            savedData.MaxFrequencyHz    = max_freq;
            savedData.NumInterpolationPoints = num_interp_points;
            savedData.Fs_Hz             = Fs;
             save(outputDataFilename, '-struct', 'savedData');
             fprintf('Successfully saved average CP data.\n');
         catch ME_save
             warning('Error saving average CP data to %s: %s\n', outputDataFilename, ME_save.message);
         end
     end
end

disp('✅ Done! Combined script finished processing all specified files.');
if totalProcessedRuns > 0
    disp([' -> Final ''Overall_Average_FFTs_All_Files'' figure generated (or warnings issued).']);
    disp([' -> Average data saved to ''', outputDataFilename, ''' (or warnings issued).']);
else
    disp(' -> No runs were successfully processed.')
end

% Helper function (keep outside main script or ensure it's defined)
function out = ifelse(condition, true_text, false_text)
    if condition
        out = true_text;
    else
        out = false_text;
    end
end