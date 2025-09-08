//
//  Copyright 2002-2007 Rick Desper, Olivier Gascuel
//  Copyright 2007-2014 Olivier Gascuel, Stephane Guindon, Vincent Lefort
//
//  This file is part of FastME.
//
//  FastME is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
//
//  FastME is distributed in the hope that it will be useful,
//  but WITHOUT ANY WARRANTY; without even the implied warranty of
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//  GNU General Public License for more details.
//
//  You should have received a copy of the GNU General Public License
//  along with FastME.  If not, see <http://www.gnu.org/licenses/>
//


#include "subtrees_f.h"

/* calcUpAverages will ensure that A[e->head->index][f->head->index]
 * is filled for any f >= g.
 * Works recursively */

/*********************************************************/

double get_longest_branch(double** S, int n_subtrees){
	double longest_branch = 0;
	for(int i=0; i<n_subtrees; i++) {
		if(S[i][2] > longest_branch) longest_branch = S[i][2];
	}
	return longest_branch;
}


void computeMaxUp(edge* f, double** S, int n_subtrees){
	double max_up;
	edge* sibling;
		max_up = S[f->tail->mat_index + n_subtrees -1][2];  // subtree from tail up (not including parent-parent edge)
		if (f->tail->parentEdge->distance > max_up) max_up = f->tail->parentEdge->distance; // reduntant for root
		sibling = siblingEdge(f);
		if (sibling->distance > max_up) max_up = sibling->distance;
			if(not leaf(sibling->head)) {
				if (S[sibling->head->mat_index -1][2] > max_up) max_up = S[sibling->head->mat_index -1][2];
			}
			
		S[f->head->mat_index + n_subtrees -1][2] = max_up;
		
}


/*********************************************************/

void subtrees_features (tree *T, double **D, double **A, double ** S, int n_taxa, int n_subtrees)
{

	/* Function to compute subtrees properties: [0] num nodes, [1] total brach length, [2] max branch length.
	Subtrees are indexed by the attribute mat_index*/
	edge *e, *f, *exclude;
	node *u,*v;
	

	e = T->root->leftEdge;
	f = depthFirstTraverse (T, nullptr);

	double max_length = 1000000;

	while (nullptr != f)
	{
		if (leaf (f->head))
		{

			S[f-> head ->mat_index - 1][0] = 1;
			S[f-> head ->mat_index + n_subtrees - 1][0] = n_taxa - 1;

			S[f-> head ->mat_index - 1][1] = f->distance;
			S[f-> head ->mat_index + n_subtrees - 1][1] = T->weight - f->distance;

			S[f-> head ->mat_index - 1][2] = f->distance;
		}
		else
		{
			u = f->head->leftEdge->head;
			v = f->head->rightEdge->head;

			S[f -> head -> mat_index - 1][0] = S[u -> mat_index - 1][0] + S[v -> mat_index - 1][0];
			S[f -> head -> mat_index + n_subtrees - 1][0] = n_taxa - S[f -> head -> mat_index - 1][0];

			S[f -> head -> mat_index - 1][1] = S[u-> mat_index - 1][1] + S[v-> mat_index - 1][1];
			S[f -> head -> mat_index + n_subtrees - 1][1] = T->weight - S[f -> head -> mat_index - 1][1];
			if(f ->tail != T->root) S[f -> head -> mat_index + n_subtrees - 1][1] -= f-> distance; 
			
			if (S[u-> mat_index - 1][2] > S[v-> mat_index - 1][2]) S[f -> head -> mat_index - 1][2] = S[u-> mat_index - 1][2];
			else S[f -> head -> mat_index - 1][2] = S[v-> mat_index - 1][2];

		}
		if (f->distance > max_length) max_length = f->distance;
		// std::cout<<f->head->mat_index<<std::endl;
		f = depthFirstTraverse (T, f);
	}



	S[n_taxa + n_subtrees - 1][2] = e->distance;
	f = T->root->leftEdge;

	edge* sibling;

	while (nullptr != f->head->leftEdge){
			f = f->head->leftEdge;
			computeMaxUp(f, S, n_subtrees);
	}	


	while (T->root != f->tail) {
			

		if (f->tail->leftEdge == f)	{	
			/* if e is a left-oriented edge,
										* we skip the entire tree cut
										* below e, and find least edge */
			f = f->tail->rightEdge;
			computeMaxUp(f, S, n_subtrees);
			while (nullptr != f->head->leftEdge){
				f = f->head->leftEdge;
				computeMaxUp(f, S, n_subtrees);
				
			}
		}

		else	{	/* if e is a right-oriented edge,
					* we have already looked at its
					* sibling and everything below e, so we move up */
			f = f->tail->parentEdge;
		}

		// std::cout<<f->head->mat_index<<std::endl;


	}
	// for (int i=0; i < n_subtrees; i ++) std::cout<<"down "<<i + 1<<"  "<<S[i][0]<<" "<<S[i][1]<<" "<<S[i][2]<<std::endl;
	// for (int i=0; i < n_subtrees; i ++) std::cout<<"up "<<i + 1<<"  "<<S[i + n_subtrees][0]<<" "<<S[i + n_subtrees][1]<<" "<<S[i + n_subtrees][2]<<std::endl;

	// for (int i=0; i < n_subtrees; i ++) std::cout<<"up "<<i + 1<<"  "<<S[i + n_subtrees][0]<<" "<<S[i + n_subtrees][1]<<" "<<S[i + n_subtrees][2]<<std::endl;	

	
	return;
}

