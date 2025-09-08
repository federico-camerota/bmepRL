struct results {
    int nni_counts;
    int spr_counts;
    int* solution_adjs;
    double*  objs;
};


struct Features {
    double tree_length;
    int n_moves;
    short* moves;
    double* features;
};

struct BatchFeatures {
    int n_rows;
    int* n_moves;
    short* moves;
    double* features;
    double* tree_length;
};


struct BSPRresults {
    int total_spr;
    int* spr_counts;
    int* solution_adjs;
    double*  objs;
};