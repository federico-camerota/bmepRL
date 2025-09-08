#include <iostream>
#include "fastme.h"
#include <vector>



void run(double **d, int **init_adj, int* solution_mat, int n_taxa, int m, double & obj_val, int & nni_count, int & spr_count)
{

	time_t t_beg, t_end;

	tree *T = nullptr;

	int **sparse_A;
	sparse_A = get_sparse_A(init_adj, m);


	T = adj_to_tree(sparse_A, n_taxa, m);
	for (int i = 0; i < m; i++)
		delete[] sparse_A[i];
	delete[] sparse_A;

	int i = 0;

	int numSpecies = n_taxa;
	int setCounter = 0;

	int nniCount, sprCount, repCounter, repToPrint, printedRep;

	int seqLength = -1;

	double **A;
	A = nullptr;

	nniCount = sprCount = repCounter = 0;
	setCounter++;

	A = initDoubleMatrix(m);

	T = ImproveTree(T, d, A, &nniCount, &sprCount);

	tree_to_adj_mat(T, solution_mat);

	// explainedVariance (D, T, numSpecies, options->precision, options->input_type, options->fpO_stat_file);

	deleteMatrix(A, m);

	obj_val = T -> weight;
	nni_count = nniCount;
	spr_count = sprCount;

	deleteTree(T);

}

tree *ImproveTree(tree *T0, double **D, double **A,
				  int *nniCount, int *sprCount)
{
	// T0 = ME
	// T1 = ME + NNI
	// T2 = ME + SPR
	// T3 = ME + NNI + SPR
	tree *T1, *T2, *T3;

	T1 = T2 = T3 = nullptr;

	// Print tree length
	makeBMEAveragesTable(T0, D, A);
	assignBMEWeights(T0, A);
	weighTree(T0);

	// std::cout << "Tree length is " << T0->weight << std::endl;

	// std::cout << "NNI" << std::endl;

	T1 = copyTree(T0);

	makeBMEAveragesTable(T1, D, A);

	bNNI(T1, A, nniCount);
	assignBMEWeights(T1, A);
//	#pragma omp critical
//	{
//	    int thread_num = omp_get_thread_num();
//	    std::cout << "Performed NNI(s) " << *nniCount << " "<< thread_num<<std::endl;
//	}


//	std::cout << "SPR" << std::endl;

	T2 = copyTree(T0);

	makeBMEAveragesTable(T2, D, A);
	SPR(T2, D, A, sprCount);
	assignBMEWeights(T2, A);


	if (nullptr != T1)
		weighTree(T1);

	if (nullptr != T2)
		weighTree(T2);

	if (nullptr != T1)
	{
		if (T0->weight > T1->weight)
		{
			deleteTree(T0);
			T0 = T1; // using T0 as the place to store the minimum evolution tree in all cases
			T1 = nullptr;
		}
	}
	else if (nullptr != T1)
		deleteTree(T1);

	if (nullptr != T2)
	{
		if (T0->weight > T2->weight)
		{
			deleteTree(T0);
			T0 = T2;
			T2 = nullptr;
		}
	}
	else if (nullptr != T2)
		deleteTree(T2);

	return T0;
}


void run_BSPR(double **d, int **init_adj, int* solution_mat, int n_taxa, int m, double & obj_val, int max_steps, std::vector<double> & spr_vals)
{

	time_t t_beg, t_end;

	tree *T = nullptr;

	int **sparse_A;

	sparse_A = get_sparse_A(init_adj, m);


	T = adj_to_tree(sparse_A, n_taxa, m);
	for (int i = 0; i < m; i++)
		delete[] sparse_A[i];
	delete[] sparse_A;

	int i = 0;

	int numSpecies = n_taxa;


	double **A;
	A = nullptr;



	A = initDoubleMatrix(m);

	T = ImproveTreeWithBSPR(T, d, A, max_steps, spr_vals);

	tree_to_adj_mat(T, solution_mat);

	// explainedVariance (D, T, numSpecies, options->precision, options->input_type, options->fpO_stat_file);

	deleteMatrix(A, m);

	obj_val = T -> weight;

	deleteTree(T);

}

// void run_BSPR_edges(double **d, int* edges_, int* final_edges, int n_taxa, int m, int n_edges, double & obj_val, int max_steps, std::vector<double> & spr_vals)
// {

// 	time_t t_beg, t_end;

// 	tree *T = nullptr;

// 	int **sparse_A;

// 	sparse_A = get_sparse_A_from_edge(edges_, n_edges, m);


// 	T = adj_to_tree(sparse_A, n_taxa, m);
// 	for (int i = 0; i < m; i++)
// 		delete[] sparse_A[i];
// 	delete[] sparse_A;

// 	int i = 0;

// 	int numSpecies = n_taxa;


// 	double **A;
// 	A = nullptr;



// 	A = initDoubleMatrix(m);

// 	T = ImproveTreeWithBSPR(T, d, A, max_steps, spr_vals);

// 	// tree_to_adj_mat(T, solution_mat);

// 	// explainedVariance (D, T, numSpecies, options->precision, options->input_type, options->fpO_stat_file);

// 	deleteMatrix(A, m);

// 	obj_val = T -> weight;

// 	deleteTree(T);

// }


tree *ImproveTreeWithBSPR(tree *T0, double **D, double **A, int max_steps, std::vector<double> &spr_vals)
{
	// T0 = ME
	// T1 = ME + NNI
	// T2 = ME + SPR
	// T3 = ME + NNI + SPR
	tree *T2, *T3;

	T2 = T3 = nullptr;

	weighTree(T0);


	T2 = copyTree(T0);

	makeBMEAveragesTable(T2, D, A);
	SPR_counted(T2, D, A, max_steps, spr_vals);
	assignBMEWeights(T2, A);


	if (nullptr != T2)
		weighTree(T2);

	if (nullptr != T2)
	{
		if (T0->weight > T2->weight)
		{
			deleteTree(T0);
			T0 = T2;
			T2 = nullptr;
		}
	}
	else if (nullptr != T2)
		deleteTree(T2);

	return T0;
}

void get_branch_length(double **d, int **init_adj, int n_taxa, int m, int* edge_idx, double* branch_lenght)
{

	tree *T = nullptr;

	int **sparse_A;
	sparse_A = get_sparse_A(init_adj, m);

	T = adj_to_tree(sparse_A, n_taxa, m);

	for (int i = 0; i < m; i++)
		delete[] sparse_A[i];
	delete[] sparse_A;

	double **A;

	A = initDoubleMatrix(m);

	makeBMEAveragesTable (T, d, A);
	assignBMEWeights (T, A);
	edge *e;
	e = depthFirstTraverse (T, nullptr);
	int i = 0;
	while (nullptr != e)
	{
		edge_idx[i*2] = e->head->index;
		edge_idx[i*2 + 1] = e->tail->index;
		branch_lenght[i] = e->distance;
		e = depthFirstTraverse (T, e);
		i++;
	}

	// explainedVariance (D, T, numSpecies, options->precision, options->input_type, options->fpO_stat_file);

	deleteMatrix(A, m);

	deleteTree(T);

}



// void compute_features(double **d, int **init_adj, int* solution_mat, int n_taxa, int m, double & obj_val, int max_steps, std::vector<double> & spr_vals)
// {

// 	time_t t_beg, t_end;

// 	tree *T = nullptr;

// 	int **sparse_A;

// 	sparse_A = get_sparse_A(init_adj, m);


// 	T = adj_to_tree(sparse_A, n_taxa, m);
// 	for (int i = 0; i < m; i++)
// 		delete[] sparse_A[i];
// 	delete[] sparse_A;

// 	int i = 0;

// 	int numSpecies = n_taxa;


// 	double **A;
// 	A = nullptr;
        
// 	weighTree(T);
	

// 	A = initDoubleMatrix(m);
	

// 	makeBMEAveragesTableForFeatures(T, d, A);

	

// 	edge* e;
// 	edge* f;
// 	for (e = T->root->leftEdge; nullptr != e; e = depthFirstTraverse (T, e)){
// 		for (f = e; nullptr != f; f = depthFirstTraverse (T, f)) {	
// 			std::cout<<e->tail->mat_index<<" "<<f->head->mat_index<<std::endl;
// 		}
// 	}

// 	assignBMEWeights(T, A);
// 	std::cout<<"fast me length "<<T->weight<< " " << T->size<<std::endl;

// 	print_matrix(A, m, m);

// 	printTree(T);
// 	SPR_counted(T, d, A, max_steps, spr_vals);
// 	assignBMEWeights(T, A);

// 	deleteMatrix(A, m);

// 	obj_val = T -> weight;

// 	deleteTree(T);

// }
