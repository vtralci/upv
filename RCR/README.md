# RCR · Knowledge Representation and Reasoning

Rule-based systems and ontologies in Python, from the BSc in Artificial Intelligence at the Universitat Politècnica de València (UPV). Notebooks are written in Spanish.

## Rule-based systems (CLIPS)

| Notebook | Problem |
|----------|---------|
| [Drink-serving robots](practices/3/P3_SBR_robots_bebidas-1.ipynb) | Designing the fact base, rules and goal state |
| [University library](practices/3/practica3.ipynb) | Loans, overdue incidents and user blocking ([initial fact and rule base](practices/3/biblioteca.txt)) |
| [Building security](practices/3/seguridad_edificio.ipynb) | Intrusion detection from campus sensors and the resulting actions |

## Ontology tutorials (Owlready2)

| Notebook | What it covers |
|----------|----------------|
| [Owlready2 basics](tutorials/Tutorial_Owlready2_GameOntology.ipynb) | Loading and extending a video-game ontology: classes, individuals, property types |
| [Reasoning](tutorials/Tutorial_Razonamiento_Owlready2_GameOntology.ipynb) | Running a reasoner, inferences and inconsistencies |
| [SWRL rules](tutorials/Tutorial_SWRL_Owlready2_GameOntology.ipynb) | Defining, running and querying SWRL rules |

## Running the notebooks

```bash
pip install clipspy owlready2 jupyter
```

The reasoners need a Java runtime. The ontology tutorials also need `GameOntologyv3.owl`, which is not included in this repository.
