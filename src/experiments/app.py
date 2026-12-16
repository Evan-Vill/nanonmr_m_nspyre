#!/usr/bin/env python
"""
This is an example script that demonstrates the basic functionality of nspyre.
"""
import logging
from pathlib import Path

import nspyre.gui.widgets.save
import nspyre.gui.widgets.load
# import nspyre.gui.widgets.subsystem
from nspyre import MainWidget
from nspyre import MainWidgetItem
from nspyre import nspyre_init_logger
from nspyre import nspyreApp

from multiprocessing import Queue

# in order for dynamic reloading of code to work, you must pass the specifc
# module containing your class to MainWidgetItem, since the python reload()
# function does not recursively reload modules
import gui_all_instruments_2026_06_25
import gui_experiments_2026_06_25
import gui_calculations_2026_05_25
import gui_sg396_control_2026_06_26
import data_fitting

from drivers.insmgr import MyInstrumentManager

_HERE = Path(__file__).parent

def main():
    # Log to the console as well as a file inside the logs folder.
    nspyre_init_logger(
        log_level=logging.INFO,
        log_path=_HERE / '../logs',
        log_path_level=None,
        prefix=Path(__file__).stem,
        file_size=10_000_000,
    )

    status_queue = Queue()

    with MyInstrumentManager() as insmgr:
        # Create Qt application and apply nspyre visual settings.
        app = nspyreApp()

        # Create the GUI.
        main_widget = MainWidget(
            {
                'Instruments': MainWidgetItem(
                    gui_all_instruments_2026_06_25, 
                    'InstWidget', 
                    args=[status_queue],
                    stretch = (1, 1),
                ),
                # 'SRS SG396': MainWidgetItem(
                #     gui_sg396_control_2026_06_26, 
                #     'SG396Widget', 
                #     args=[status_queue],
                #     stretch = (1, 1),
                # ),
                'Experiments': MainWidgetItem(
                    gui_experiments_2026_06_25, 
                    'ExpWidget', 
                    args=[status_queue],
                    stretch = (1, 1),
                ),
                # 'Subsystems': MainWidgetItem(nspyre.gui.widgets.subsystem, 'SubsystemsWidget', args=[insmgr.subs.subsystems], stretch=(1, 1)),
                'Plots': {
                    'FlexLinePlot': MainWidgetItem(
                        gui_experiments_2026_06_25,
                        'FlexLinePlotWidgetAllDefaults',
                        stretch=(100, 100),
                    ),
                },
                'Data_Fitting': MainWidgetItem(data_fitting, 'FitterWidget', stretch=(1, 1)),
                'Calculations': MainWidgetItem(gui_calculations_2026_05_25, 'CalcWidget', stretch = (1, 1)),
                'Save': MainWidgetItem(nspyre.gui.widgets.save, 'SaveWidget', stretch=(1, 1)),
                'Load': MainWidgetItem(nspyre.gui.widgets.load, 'LoadWidget', stretch=(1, 1)),
            }
        )
        main_widget.show()

        # Run the GUI event loop.
        app.exec()
        
        # Shut down the status queue cleanly to avoid hanging processes on Windows
        status_queue.close()
        status_queue.join_thread()

# if using the nspyre ProcessRunner, the main code must be guarded with if __name__ == '__main__':
# see https://docs.python.org/2/library/multiprocessing.html#windows
if __name__ == '__main__':
    main()
