function [avg_pesq, avg_stoi] = eval_metrics(clean_list, enhanced_list)
    % Usage:
    % clean_list = {'clean1.wav','clean2.wav'};
    % enhanced_list = {'enh1.wav','enh2.wav'};
    N = length(clean_list);
    pesq_scores = zeros(N,1);
    stoi_scores = zeros(N,1);
    for i=1:N
        [clean, fs] = audioread(clean_list{i});
        [enh, fs2] = audioread(enhanced_list{i});
        assert(fs==fs2);
        pesq_scores(i) = pesq(clean, enh, fs); % requires PESQ toolbox
        stoi_scores(i) = stoi(clean, enh, fs); % requires STOI toolbox
    end
    avg_pesq = mean(pesq_scores);
    avg_stoi = mean(stoi_scores);
end
