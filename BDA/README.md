# BDA · Databases (Bases de Datos)

SQL work for the databases course of the BSc in Artificial Intelligence at the Universitat Politècnica de València (UPV), written for Oracle Database. Comments and statements are in Spanish.

## Contents

| File | What it covers |
|------|----------------|
| [Query notebook](notebook.sqlnb) | `SELECT` exercises on a film database, including universal quantification with nested `NOT EXISTS` |
| [Practice 2: schema](2/Pr_ctica_2/Practica2_creacion_esquema.sql) | Table creation for a sports tournament (countries, teams, players, staff, venues, phases) with primary, unique and check constraints |
| [Practice 2: data and queries](2/Pr_ctica_2/p2.sqlnb) | Sample inserts and queries over that schema |
| [Practice 2: statement](2/Pr_ctica_2/Pr_ctica_2_sesion2.pdf) | Course handout |
| [Session settings](login.sql) | Spanish NLS locale and date formats |

## Running

Open the `.sqlnb` files in VS Code with the Oracle SQL Developer extension, connected to an Oracle instance. Run `login.sql` first (adjust the path in the notebook to your local copy). The schema script **drops existing tables** with the same names before creating them, so use a scratch schema.
