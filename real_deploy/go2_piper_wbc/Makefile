IMAGE ?= go2piper-wbc:humble
CONFIG ?= $(CURDIR)/config/robot.yaml

.PHONY: build readonly damping policy fake preflight teleop shell

build:
	GO2PIPER_IMAGE=$(IMAGE) ./scripts/build.sh

readonly:
	GO2PIPER_IMAGE=$(IMAGE) CONFIG_FILE=$(CONFIG) ./scripts/run.sh readonly

damping:
	GO2PIPER_IMAGE=$(IMAGE) CONFIG_FILE=$(CONFIG) ./scripts/run.sh damping

policy:
	GO2PIPER_IMAGE=$(IMAGE) CONFIG_FILE=$(CONFIG) ./scripts/run.sh policy

fake:
	GO2PIPER_IMAGE=$(IMAGE) CONFIG_FILE=$(CONFIG) ./scripts/run.sh fake

preflight:
	GO2PIPER_IMAGE=$(IMAGE) CONFIG_FILE=$(CONFIG) ./scripts/run.sh preflight

teleop:
	GO2PIPER_IMAGE=$(IMAGE) CONFIG_FILE=$(CONFIG) ./scripts/run.sh teleop

shell:
	GO2PIPER_IMAGE=$(IMAGE) CONFIG_FILE=$(CONFIG) ./scripts/run.sh shell
