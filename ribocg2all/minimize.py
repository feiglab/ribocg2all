# minimize_charmm_openmm.py
import openmm
import openmm.app as app
import openmm.unit as unit
import time 

def minimize_aa(filename):
    file_name = (filename.split("/")[-1]).split(".")[0]

    # load pdb and psf file
    psf = app.CharmmPsfFile(file_name+".psf")
    pdb = app.PDBFile(file_name+".pdb")

    # load charmm parameter file
    params = app.CharmmParameterSet('all2aa/par_all36_na.prm')  # 只用 prm

    # build system
    system = psf.createSystem(params=params,
                            nonbondedMethod=app.NoCutoff,  # PME 可換成 app.PME
                            constraints=app.HBonds
                            )

    # setup integrator
    integrator = openmm.LangevinIntegrator(
        300*unit.kelvin,         # 溫度
        1.0/unit.picoseconds,    # 摩擦係數
        0.002*unit.picoseconds   # timestep
    )
    
    # setup simulation
    simulation = app.Simulation(psf.topology, system, integrator)
    simulation.context.setPositions(pdb.positions)
    
    # minimization
    print("Initial energy:", simulation.context.getState(getEnergy=True).getPotentialEnergy())
    simulation.minimizeEnergy(maxIterations=100)
    print("minimize energy:", simulation.context.getState(getEnergy=True).getPotentialEnergy())

    # output pdb file
    positions = simulation.context.getState(getPositions=True).getPositions()
    app.PDBFile.writeFile(simulation.topology, positions, open(file_name+".pdb", 'w'))
    print("save!")