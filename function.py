from xml.dom.minidom import Element
from catkit.gen.adsorption import AdsorptionSites
from catkit.gen.surface import SlabGenerator
from catkit.gen.adsorption import Builder
from ase import Atom
from catkit.build import molecule
from ase.build import bulk
from ase.io import write
import math
import ase
from ase.build import bulk
from ase.calculators.emt import EMT
from catkit.build import surface
from ase.db import connect
from ase.calculators.emt import EMT
import random
from ase import Atoms
from ase.data import atomic_numbers
from ase.db import connect
from ase.calculators.emt import EMT
from ase.db import connect
from ase.build import fcc111, add_adsorbate
from ase.constraints import FixAtoms
from ase.optimize import BFGS
from catkit.build import molecule
from catkit.gen.surface import SlabGenerator
from catkit.gen.adsorption import Builder
from ase.build import bulk
import ase
import math
from ase.lattice.cubic import BodyCenteredCubic
import numpy as np
import random
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import time
import os
import multiprocessing
from itertools import groupby
import pdb

def get_adsorption_sites(slab):
    sites = AdsorptionSites(slab)
    coordinates = sites.get_coordinates()
    connectivity = sites.get_connectivity()
    topology = sites.get_topology()
    coordinates = coordinates.tolist()

    for con in connectivity:
        if con == 3:
            indexes = connectivity.index(con)
        else:
            pass

    for i in range(indexes):
        del coordinates[0]
        del topology[0]
    return coordinates

def get_distance(a, b):
    ab0 = a[0]-b[0]
    ab1 = a[1]-b[1]
    ab2 = a[2]-b[2]
    return math.sqrt(ab0*ab0+ab1*ab1+ab2*ab2)

def mutation(parentGenes):
    genesets = [47,79,27,29,26,77,46,78]
    childGenes = parentGenes
    for i in range(1):
        index = random.randrange(0, len(parentGenes))
        newGene, alternate = random.sample(genesets, 2)
        if newGene == childGenes[index]:
            childGenes[index] = alternate
        else:
            childGenes[index] = newGene
    return childGenes

def cut(parent1, parent2,percent_2):
    import pdb

    percent_1 = 1-percent_2
    parent1_cell = parent1.get_cell().tolist()
    parent2_cell = parent2.get_cell().tolist()
    newarr = np.multiply(parent2_cell[0], percent_1)
    cut_direction = random.choice([0, 1,2])

    parent1_position = parent1.get_positions().tolist()
    parent2_position = parent2.get_positions().tolist()

    parent1_element_after_cut = parent1.get_chemical_symbols()
    parent1_position_after_cut = parent1_position
    parent2_element_after_cut = parent2.get_chemical_symbols()
    parent2_position_after_cut = parent2_position
    parent1_remove_index = []
    parent2_remove_index = []
    for i in parent1_position_after_cut:
        if float(i[cut_direction]) <= (float(parent1.cell[cut_direction][cut_direction]*percent_1)):
            index = parent1_position_after_cut.index(i)
            parent1_remove_index.append(index)
    for remove_index in sorted(parent1_remove_index)[::-1]:
        parent1_position_after_cut.pop(remove_index)
        parent1_element_after_cut.pop(remove_index)

    for i in parent2_position_after_cut:

        if float(i[cut_direction]) > (float(parent1.cell[cut_direction][cut_direction]*percent_1)):

            index = parent2_position_after_cut.index(i)
            parent2_remove_index.append(index)
    for remove_index in sorted(parent2_remove_index)[::-1]:

        parent2_position_after_cut.pop(remove_index)
        parent2_element_after_cut.pop(remove_index)

    parent1_atom_number = len(parent1_element_after_cut)
    child_element = parent1_element_after_cut+parent2_element_after_cut
    child_position = parent1_position_after_cut+parent2_position_after_cut
    zip_child = zip(child_element, child_position)
    sorted_child = sorted(zip_child, key=lambda x: x[0])
    child_element, child_position = zip(*sorted_child)

    count_element = dict()
    child_symbols = ""
    for item in child_element:
        if item in count_element:
            count_element[item] += 1
        else:
            count_element[item] = 1

    for i in count_element.keys():
        child_symbols = child_symbols+str(i)+str(count_element[i])
    child = Atoms(symbols=child_symbols,
                  positions=child_position, cell=parent1_cell)
    return child

def child_relax(child, parent1_atom_number, cut_direction):

    distance = ase.neighborlist.natural_cutoffs(child)
    ref_matrix = np.zeros(len(child)**2).reshape(len(child), len(child))
    for i in range(0, len(child)):
        for j in range(0, len(child)):
            ref_matrix[i][j] = (distance[i]+distance[j])*1

    real_matrix = np.zeros(len(child)**2).reshape(len(child), len(child))
    for i in range(0, len(child)):
        for j in range(0, len(child)):
            real_matrix[i][j] = get_distance(
                child[i].position, child[j].position)

    logical_matrix = np.logical_and(
        real_matrix <= ref_matrix, real_matrix != 0)
    loop = 0
    while (True in logical_matrix):

        for i in range(parent1_atom_number, len(child)):

            child[i].position[cut_direction] = child[i].position[cut_direction]+0.1

        child.cell[cut_direction][cut_direction] = child.cell[cut_direction][cut_direction]+0.1
        for i in range(0, len(child)):
            for j in range(0, len(child)):
                real_matrix[i][j] = get_distance(
                    child[i].position, child[j].position)
        logical_matrix = np.logical_and(
            real_matrix <= ref_matrix, real_matrix != 0)
        delta_matrix = ref_matrix-real_matrix

        loop = loop+1

    return child

def get_neighbor(atoms, coordinate):
    atoms_order = atoms.get_atomic_numbers().tolist()
    atoms_of_sites = []
    all_distances = []
    i = 0
    for atoms_position in atoms.get_positions():
        atoms_position = atoms_position.tolist()
        distance = get_distance(atoms_position, coordinate)
        atoms_of_sites.append(atoms_order[i])
        all_distances.append(distance)
        i += 1
    atoms_distances = zip(atoms_of_sites, all_distances)
    sorted_atoms_distance = sorted(atoms_distances, key=lambda x: x[1])

    results = zip(*sorted_atoms_distance)
    atoms_rank, distances = [list(x) for x in results]

    neighbor = atoms_rank[1:10]
    neighbor_3=atoms_rank[1:4]
    neighbor_3_9=atoms_rank[4:10]

    return neighbor,neighbor_3,neighbor_3_9
