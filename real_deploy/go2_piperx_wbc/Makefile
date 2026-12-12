IMAGE ?= go2piperx-wbc:humble
CONFIG ?= $(CURDIR)/config/robot.yaml

.PHONY: build readonly damping policy fake preflight teleop shell

build:
	GO2PIPERX_IMAGE=$(IMAGE) ./scripts/build.sh

readonly:
	GO2PIPERX_IMAGE=$(IMAGE) CONFIG_FILE=$(CONFIG) ./scripts/run.sh readonly

damping:
	GO2PIPERX_IMAGE=$(IMAGE) CONFIG_FILE=$(CONFIG) ./scripts/run.sh damping

policy:
	GO2PIPERX_IMAGE=$(IMAGE) CONFIG_FILE=$(CONFIG) ./scripts/run.sh policy

fake:
	GO2PIPERX_IMAGE=$(IMAGE) CONFIG_FILE=$(CONFIG) ./scripts/run.sh fake

preflight:
	GO2PIPERX_IMAGE=$(IMAGE) CONFIG_FILE=$(CONFIG) ./scripts/run.sh preflight

teleop:
	GO2PIPERX_IMAGE=$(IMAGE) CONFIG_FILE=$(CONFIG) ./scripts/run.sh teleop

shell:
	GO2PIPERX_IMAGE=$(IMAGE) CONFIG_FILE=$(CONFIG) ./scripts/run.sh shell
