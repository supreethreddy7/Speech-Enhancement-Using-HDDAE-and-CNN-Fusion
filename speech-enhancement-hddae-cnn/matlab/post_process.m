% Simple plotting helper: supply vectors of PESQ and STOI for conditions
function post_process(pesq_vals, stoi_vals, cond_names)
    figure;
    subplot(2,1,1);
    bar(pesq_vals); set(gca,'xticklabel',cond_names); title('PESQ by condition');
    subplot(2,1,2);
    bar(stoi_vals); set(gca,'xticklabel',cond_names); title('STOI by condition');
end
